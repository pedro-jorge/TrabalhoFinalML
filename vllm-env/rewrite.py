# reescrever.py
# Reescreve/expande o raciocínio do dataset recogna-nlp/Bode-reasoning com Qwen3-32B-AWQ via vLLM.
#
# Uso:
#   python reescrever.py --teste 10      # teste rápido (10 linhas por split)
#   python reescrever.py                 # dataset inteiro (retoma de onde parou)
#
# Rode dentro do venv, com `python` (não `uv run`).

import argparse
import json
import os
import re

from datasets import DatasetDict, load_dataset, load_from_disk
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen3-32B-AWQ"
DATASET_ID = "recogna-nlp/Bode-reasoning"
DATA_DIR = "bode_original"            # cópia local do dataset original (baixa só uma vez)
OUT_DIR = "bode_reasoning_melhorado"  # dataset final
WORK_DIR = "saida"                    # onde ficam os .jsonl de progresso
CHUNK = 256                           # salva o progresso a cada 256 linhas
MAX_TOKENS = 4096

SYSTEM = (
    "Você é um especialista em escrever raciocínios passo a passo claros, "
    "corretos e bem detalhados, em português do Brasil."
)

USER_TMPL = """Abaixo estão uma pergunta e uma resposta existente com um raciocínio fraco.
Reescreva expandindo e melhorando o raciocínio: seja explícito em cada passo, verifique os cálculos
e a lógica, e corrija erros se houver. Mantenha a resposta final correta.

Responda EXATAMENTE neste formato:
<raciocinio>
...raciocínio passo a passo melhorado...
</raciocinio>
<resposta>
...resposta final...
</resposta>

### Pergunta
{input}

### Resposta original (com raciocínio fraco)
{output}
"""

# Tolerante: aceita <raciocinio> ou <think> na saída do modelo.
PAT = re.compile(
    r"<(?:raciocinio|think)>(.*?)</(?:raciocinio|think)>\s*<resposta>(.*?)(?:</resposta>|$)",
    re.S,
)


def load_data():
    """Carrega o dataset do disco; se não existir, baixa e salva."""
    if os.path.exists(DATA_DIR):
        print(f"Dataset carregado de {DATA_DIR}/")
        return load_from_disk(DATA_DIR)
    print(f"Baixando {DATASET_ID} ...")
    ds = load_dataset(DATASET_ID)
    ds.save_to_disk(DATA_DIR)
    print(f"Dataset salvo em {DATA_DIR}/")
    return ds


def build_messages(row):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TMPL.format(input=row["input"], output=row["output"])},
    ]


def jsonl_path(name):
    os.makedirs(WORK_DIR, exist_ok=True)
    return os.path.join(WORK_DIR, f"{name}_novo.jsonl")


def run_split(llm, ds, name, params):
    path = jsonl_path(name)

    # Retomada: só conta como pronto o que foi parseado com sucesso.
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                if d["output_novo"] is not None:
                    done.add(d["id"])

    pendentes = [r for r in ds if r["id"] not in done]
    print(f"[{name}] {len(done)} prontos, {len(pendentes)} pendentes")

    ok_total = 0
    with open(path, "a") as f:
        for i in range(0, len(pendentes), CHUNK):
            lote = pendentes[i : i + CHUNK]
            outs = llm.chat(
                [build_messages(r) for r in lote],
                params,
                # o raciocínio já faz parte do conteúdo da resposta; thinking nativo só dobraria o custo
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=True,
            )
            ok_lote = 0
            for r, o in zip(lote, outs):
                comp = o.outputs[0]
                txt = comp.text.strip()
                m = PAT.search(txt)
                truncado = comp.finish_reason == "length"
                if m and not truncado:
                    novo = f"<think>\n{m.group(1).strip()}\n</think>\n\n{m.group(2).strip()}"
                    ok_lote += 1
                else:
                    novo = None
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "output_novo": novo,                   # None se falhou
                            "bruto": None if novo else txt,        # guardado para inspeção
                            "finish_reason": comp.finish_reason,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            ok_total += ok_lote
            feito = min(i + CHUNK, len(pendentes))
            print(f"[{name}] {feito}/{len(pendentes)} | parse ok neste lote: {ok_lote}/{len(lote)}")

    if pendentes:
        print(f"[{name}] parse ok total: {ok_total}/{len(pendentes)}")


def merge(ds, name):
    """Junta os resultados ao dataset. Se houver várias linhas por id, vale a última."""
    novos = {}
    path = jsonl_path(name)
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                novos[d["id"]] = d["output_novo"]

    def fn(r):
        novo = novos.get(r["id"])
        return {
            "output_original": r["output"],
            "output": novo if novo else r["output"],  # fallback: mantém o original
            "reescrito": novo is not None,
        }

    return ds.map(fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", type=int, default=None, help="processa só N linhas por split")
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    args = ap.parse_args()

    ds = load_data()

    llm = LLM(
        model=MODEL,
        max_model_len=args.max_len,
        gpu_memory_utilization=args.gpu_util,
    )
    params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=MAX_TOKENS)

    for split in args.splits:  # test primeiro, para validar rápido
        sub = ds[split] if args.teste is None else ds[split].select(range(args.teste))
        run_split(llm, sub, split, params)

    final = DatasetDict({s: merge(ds[s], s) for s in ds.keys()})
    out = OUT_DIR if args.teste is None else OUT_DIR + "_teste"
    final.save_to_disk(out)

    for s in final:
        n = sum(final[s]["reescrito"])
        print(f"[{s}] reescritas: {n}/{len(final[s])}")
    print(f"Salvo em {out}/")


if __name__ == "__main__":
    main()