# treinar_bode_reasoning.py
# Reprodução do Bode Reasoning (PROPOR 2026) com Qwen3-8B.
# Hiperparâmetros da seção 3.1 do paper: LoRA r=32, alpha=64, dropout 0.05 em todas as
# projeções lineares, 2 épocas, batch efetivo 8, AdamW 8-bit, lr 2e-5, scheduler linear,
# warmup 0.03, weight decay 0.01, seed 3407, max_length 7500, gradient checkpointing, NF4.
#
# Uso:
#   python treinar_bode_reasoning.py --teste                  # 20 passos: valida formato e memória
#   python treinar_bode_reasoning.py                          # reprodução: dataset ORIGINAL
#   python treinar_bode_reasoning.py --mix                    # + Bode-mix-no-reasoning (como no paper)
#   python treinar_bode_reasoning.py --data bode_reasoning_melhorado --only-rewritten --out bode-8b-reescrito
#   python treinar_bode_reasoning.py --resume                 # retoma do último checkpoint

import argparse
import os

import torch
from datasets import concatenate_datasets, load_dataset, load_from_disk
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-8B"
HUB_ID = "recogna-nlp/Bode-reasoning"
MIX_ID = "recogna-nlp/Bode-mix-no-reasoning"

PROMPT_TMPL = "<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def normalize(out: str) -> str:
    """Deixa a saída no formato do Qwen3: <think>\\n...\\n</think>\\n\\nresposta."""
    out = out.strip()
    if "</think>" in out:
        pre, post = out.split("</think>", 1)
        pre = pre.strip()
        if not pre.startswith("<think>"):
            pre = "<think>\n" + pre
        return pre.rstrip() + "\n</think>\n\n" + post.strip()
    return EMPTY_THINK + out   # exemplo sem raciocínio: bloco <think> vazio (padrão do Qwen3)


def to_pc(row, col):
    return {
        "prompt": PROMPT_TMPL.format(input=row["input"].strip()),
        "completion": normalize(row[col]) + "<|im_end|>",
    }


def load_split(path, split):
    if os.path.exists(path):
        return load_from_disk(path)[split]
    ds = load_dataset(HUB_ID)
    ds.save_to_disk(path)
    return ds[split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bode_original", help="dataset salvo em disco (original ou reescrito)")
    ap.add_argument("--col", default="output", help="coluna com o raciocínio+resposta")
    ap.add_argument("--only-rewritten", action="store_true", help="usa só linhas com reescrito=True")
    ap.add_argument("--mix", action="store_true", help="adiciona o Bode-mix-no-reasoning ao treino")
    ap.add_argument("--out", default="bode-reasoning-8b-lora")
    ap.add_argument("--max-len", type=int, default=7500)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=1)       # batch efetivo = bs * accum = 8 (como no paper)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--bf16", action="store_true", help="LoRA em bf16 em vez de 4-bit NF4")
    ap.add_argument("--teste", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)

    # ---------- dados ----------
    train = load_split(args.data, "train")
    test = load_split(args.data, "test")
    print("Colunas:", train.column_names)

    if args.only_rewritten:
        train = train.filter(lambda r: r["reescrito"])
        test = test.filter(lambda r: r["reescrito"])

    train_pc = train.map(lambda r: to_pc(r, args.col), remove_columns=train.column_names)
    test_pc = test.map(lambda r: to_pc(r, args.col), remove_columns=test.column_names)

    if args.mix:
        mix = load_dataset(MIX_ID)
        mtrain = mix["train"]
        if not {"input", "output"} <= set(mtrain.column_names):
            raise SystemExit(f"Colunas inesperadas no mix: {mtrain.column_names}. Ajuste to_pc para esse formato.")
        mtrain = mtrain.map(lambda r: to_pc(r, "output"), remove_columns=mtrain.column_names)
        train_pc = concatenate_datasets([train_pc, mtrain]).shuffle(seed=3407)
        print(f"Mix adicionado: {len(mtrain)} exemplos")

    eval_pc = test_pc.shuffle(seed=3407).select(range(min(200, len(test_pc))))

    # Checagem do formato: quantos exemplos têm raciocínio de verdade?
    com_think = sum("<think>\n\n</think>" not in c for c in train_pc["completion"])
    print(f"Treino: {len(train_pc)} exemplos | com raciocínio: {com_think} | sem: {len(train_pc) - com_think}")
    print("\n--- EXEMPLO FORMATADO ---")
    print(train_pc[0]["prompt"] + train_pc[0]["completion"][:1200], "...\n")

    if args.teste:
        train_pc = train_pc.select(range(min(160, len(train_pc))))
        eval_pc = eval_pc.select(range(10))

    # ---------- modelo ----------
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    if not args.bf16:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
    model.config.use_cache = False

    lora = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=20 if args.teste else -1,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=0.03,   # float < 1 = proporção dos passos totais (equivale ao antigo warmup_ratio)
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        seed=3407,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_len,            # trunca em 7500 tokens, como no paper
        completion_only_loss=True,          # loss só na resposta
        packing=False,
        logging_steps=5 if args.teste else 10,
        eval_strategy="steps",
        eval_steps=5 if args.teste else 250,
        save_strategy="steps",
        save_steps=10 if args.teste else 250,
        save_total_limit=2,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_pc,
        eval_dataset=eval_pc,
        processing_class=tok,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Adaptador salvo em {args.out}/")

    # ---------- teste rápido de geração ----------
    trainer.model.eval()
    trainer.model.config.use_cache = True
    pergunta = test[0]["input"]
    text = tok.apply_chat_template(
        [{"role": "user", "content": pergunta}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    inputs = tok(text, return_tensors="pt").to(trainer.model.device)
    with torch.inference_mode():
        out = trainer.model.generate(
            **inputs, max_new_tokens=1024, do_sample=True,
            temperature=0.6, top_p=0.95, top_k=20,   # configuração de geração usada no paper
        )
    print("\n=== TESTE ===")
    print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=False))


if __name__ == "__main__":
    main()