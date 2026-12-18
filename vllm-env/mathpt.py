# mathpt.py
# Compara adaptadores LoRA do Qwen3-8B no MATH-PT (múltipla escolha, 5 alternativas, acaso = 20%)
# seguindo o desenho do experimento de viabilidade (V11/V15):
#   braços  D  = direto (sem raciocínio nativo, "responda só a letra")
#           K  = Kojima ("vamos pensar passo a passo"), sem raciocínio nativo
#           TD = raciocínio nativo ligado + instrução direta
#           TK = raciocínio nativo ligado + Kojima
#   extração em 2 etapas (cadeias sem fim / sem "Resposta: X" recebem uma 2ª etapa)
#   acurácia com IC de Wilson 95%; comparações pareadas por item com McNemar exato
#
# Roda no venv do vLLM:  uv pip install py3langid
#
#   python mathpt.py gerar --dados mathpt.jsonl --n 200 --base \
#       --modelo original=recogna-nlp/bode-reasoning-8B \
#       --modelo melhorado=/home/single1/pjocamara/treino/bode-8b-reescrito
#   python mathpt.py gerar --pt --ids mathpt_out/ids_usados.json \
#       --modelo melhorado=/home/single1/pjocamara/treino/bode-8b-reescrito   # raciocínio em português
#   python mathpt.py analisar [--nomes melhorado melhorado-pt]
#   python mathpt.py graficos [--nomes melhorado melhorado-pt]        # PNGs em mathpt_out/graficos/ (uv pip install matplotlib)

import argparse
import glob
import itertools
import json
import math
import os
import random
import re
from collections import defaultdict

BASE = "Qwen/Qwen3-8B"
OUT = "mathpt_out"
MAX_LEN = 8192

INSTR_DIRETO = 'Responda apenas com a letra da alternativa correta, sem explicação, no formato "Resposta: X".'
INSTR_PT = "Raciocine inteiramente em português do Brasil, sem usar inglês em nenhum momento."
INSTR_KOJIMA = ('Vamos pensar passo a passo. Ao final, escreva a resposta no formato "Resposta: X", '
                "onde X é a letra da alternativa correta.")

# Decodificação: o PDF não especifica; usei os valores recomendados para o Qwen3 (ajuste se souber os do estudo).
ARMS = {
    "D":  dict(think=False, kojima=False, sp=dict(temperature=0.0, max_tokens=48)),
    "K":  dict(think=False, kojima=True,  sp=dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=3072)),
    "TD": dict(think=True,  kojima=False, sp=dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=6144)),
    "TK": dict(think=True,  kojima=True,  sp=dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=6144)),
}

RESP = re.compile(
    r"(?i:resposta(?:\s+final)?(?:\s+correta)?(?:\s+[ée])?\s*[:\-]?\s*(?:a\s+)?"
    r"(?:alternativa|letra|op[cç][aã]o)?)\s*\**\(?\s*([A-E])\b"
)
BOXED = re.compile(r"\\boxed\{\s*\(?([A-E])\)?\s*\}")


# ------------------------------------------------------------------ dados
def norm_row(r):
    """Mapeia uma linha do seu arquivo para o formato interno. AJUSTE AQUI se os campos forem outros."""
    def pick(*keys):
        for k in keys:
            if k in r and r[k] is not None:
                return r[k]
        raise KeyError(f"nenhum dos campos {keys} em {list(r)}")

    q = pick("enunciado", "question", "pergunta", "problem", "input")
    op = pick("alternativas", "options", "choices", "opcoes")
    gold = pick("gabarito", "answer", "resposta", "label", "gold")
    if isinstance(op, dict):
        op = [op[k] for k in sorted(op)]
    if isinstance(gold, int):
        gold = "ABCDE"[gold]
    return {
        "id": str(r.get("id", r.get("idx", ""))),
        "q": q,
        "op": op,
        "gold": str(gold).strip().upper()[:1],
        "variante": str(r.get("variante", r.get("variant", "NA"))),
    }


def load_hf():
    """MATH-PT (tiagoteixeira03/MATH-PT): 638 itens pt-BR + 419 itens pt-PT de múltipla escolha."""
    from datasets import load_dataset

    itens = []
    for cfg, var in (("ptbr_multiple_choice", "BR"), ("ptpt_multiple_choice", "PT")):
        ds = load_dataset("tiagoteixeira03/MATH-PT", cfg, split="test")
        for i, r in enumerate(ds):
            ch = r["choices"]
            op = [ch[k] for k in "ABCDE" if ch.get(k) is not None]
            itens.append({
                "id": f"{var}-{i}",              # o dataset não tem id: usa variante + posição
                "q": r["problem"],
                "op": op,
                "gold": str(r["answer"]).strip().upper()[:1],
                "variante": var,
                "nivel": r.get("level"),
            })
    return itens


def load_items(path, n, seed, ids_file):
    if path == "hf":
        itens = load_hf()
    else:
        itens = [norm_row(json.loads(l)) for l in open(path) if l.strip()]
    if ids_file:
        txt = open(ids_file).read().strip()
        ids = set(map(str, json.loads(txt))) if txt.startswith("[") else set(txt.split())
        return [it for it in itens if it["id"] in ids]
    if n and n < len(itens):
        rnd = random.Random(seed)
        por_var = defaultdict(list)
        for it in itens:
            por_var[it["variante"]].append(it)
        cota = n // len(por_var)           # metade de cada variante, como no V11
        sel = []
        for v in sorted(por_var):
            sel += rnd.sample(por_var[v], min(cota, len(por_var[v])))
        return sel
    return itens


def fmt_item(it):
    alts = "\n".join(f"{'ABCDE'[i]}) {t}" for i, t in enumerate(it["op"]))
    return f"{it['q'].strip()}\n\n{alts}"


# ------------------------------------------------------------------ extração
def extrair(text, think):
    if think:
        if "</think>" not in text:       # cadeia sem fim: sem resposta na 1ª etapa
            return None
        text = text.split("</think>")[-1]
    m = RESP.findall(text) or BOXED.findall(text)
    return m[-1] if m else None


def build_prompt(tok, it, cfg, pt=False):
    instr = INSTR_KOJIMA if cfg["kojima"] else INSTR_DIRETO
    if pt and (cfg["think"] or cfg["kojima"]):   # só nos braços com raciocínio (K, TD, TK); D não muda
        instr = f"{instr} {INSTR_PT}"
    user = f"{fmt_item(it)}\n\n{instr}"
    return tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=cfg["think"],
    )


def stage2_prompt(tok, prompt, gen, think):
    g = gen.rstrip()
    g += "\n</think>\n\n" if (think and "</think>" not in g) else "\n\n"
    while len(tok(prompt + g + "Resposta: ").input_ids) > MAX_LEN - 16:   # cabe no contexto
        g = g[: int(len(g) * 0.9)]
    return prompt + g + "Resposta: "


# ------------------------------------------------------------------ gerar
def cmd_gerar(a):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    itens = load_items(a.dados, a.n, a.seed, a.ids)
    print(f"{len(itens)} itens | variantes: { {v: sum(i['variante']==v for i in itens) for v in {i['variante'] for i in itens}} }")
    os.makedirs(OUT, exist_ok=True)
    json.dump([it["id"] for it in itens], open(f"{OUT}/ids_usados.json", "w"))

    tok = AutoTokenizer.from_pretrained(BASE)
    sufixo = "-pt" if a.pt else ""      # resultados em arquivos novos: não pula nem sobrescreve os antigos
    alvos = {"qwen3-8b" + sufixo: None} if a.base else {}
    for i, spec in enumerate(a.modelo, start=1):
        nome, caminho = spec.split("=", 1)
        if not os.path.isdir(caminho):
            caminho = snapshot_download(caminho)
        alvos[nome + sufixo] = LoRARequest(nome, i, caminho)

    llm = LLM(model=BASE, enable_lora=True, max_lora_rank=64,
              max_model_len=MAX_LEN, gpu_memory_utilization=0.90)

    for nome, lr in alvos.items():
        for arm, cfg in ARMS.items():
            if a.arms and arm not in a.arms:
                continue
            path = f"{OUT}/{nome}__{arm}.jsonl"
            if os.path.exists(path):
                print(f"[{nome}/{arm}] já existe, pulando")
                continue
            print(f"[{nome}/{arm}] etapa 1...")
            prompts = [build_prompt(tok, it, cfg, a.pt) for it in itens]
            outs = llm.generate(prompts, SamplingParams(seed=a.seed, **cfg["sp"]), lora_request=lr)

            res, pend = [], []
            for it, o in zip(itens, outs):
                c = o.outputs[0]
                pred = extrair(c.text, cfg["think"])
                res.append({"id": it["id"], "variante": it["variante"], "nivel": it.get("nivel"),
                            "gold": it["gold"],
                            "gen": c.text, "finish": c.finish_reason, "ntok": len(c.token_ids),
                            "pred": pred, "etapa": 1 if pred else None})
                if pred is None:
                    pend.append(len(res) - 1)

            if pend:                                    # 2ª etapa de extração
                print(f"[{nome}/{arm}] etapa 2 em {len(pend)} itens...")
                p2 = [stage2_prompt(tok, prompts[i], res[i]["gen"], cfg["think"]) for i in pend]
                outs2 = llm.generate(p2, SamplingParams(temperature=0.0, max_tokens=6), lora_request=lr)
                for i, o in zip(pend, outs2):
                    m = re.match(r"\s*\**\(?([A-E])\b", o.outputs[0].text)
                    if m:
                        res[i]["pred"], res[i]["etapa"] = m.group(1), 2

            for r in res:
                r["ok"] = r["pred"] == r["gold"]
            with open(path, "w") as f:
                for r in res:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            acc = 100 * sum(r["ok"] for r in res) / len(res)
            print(f"[{nome}/{arm}] acerto {acc:.1f}% | sem extração: {sum(r['pred'] is None for r in res)}")


# ------------------------------------------------------------------ analisar
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


def mcnemar(a_ok, b_ok):
    """a_ok, b_ok: listas de bool pareadas. Retorna (ganhos de A, perdas de A, p exato)."""
    g = sum(x and not y for x, y in zip(a_ok, b_ok))
    l = sum(y and not x for x, y in zip(a_ok, b_ok))
    n = g + l
    if n == 0:
        return g, l, 1.0
    k = min(g, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return g, l, min(1.0, 2 * p)


def carregar(nomes=None):
    dados = defaultdict(dict)
    for p in glob.glob(f"{OUT}/*__*.jsonl"):
        nome, arm = os.path.basename(p)[:-6].rsplit("__", 1)
        if nomes and nome not in nomes:
            continue
        dados[nome][arm] = {r["id"]: r for r in map(json.loads, open(p))}
    return dados


def pares(dados, m1, a1, m2, a2):
    ids = sorted(set(dados[m1][a1]) & set(dados[m2][a2]))
    return ([dados[m1][a1][i]["ok"] for i in ids], [dados[m2][a2][i]["ok"] for i in ids])


def raciocinio(r, arm):
    t = r["gen"]
    if arm in ("TD", "TK"):
        return t.split("</think>")[0].replace("<think>", "")
    return re.split(r"(?i)resposta\s*:", t)[0]


def cmd_analisar(a):
    dados = carregar(a.nomes)
    modelos = sorted(dados)
    arms = [x for x in ARMS if any(x in dados[m] for m in modelos)]
    print("Modelos:", modelos, "| braços:", arms)

    print("\n=== 1. Acurácia (IC de Wilson 95%) — acaso = 20% ===")
    for m in modelos:
        for arm in arms:
            if arm not in dados[m]:
                continue
            rs = list(dados[m][arm].values())
            k, n = sum(r["ok"] for r in rs), len(rs)
            lo, hi = wilson(k, n)
            print(f"{m:<18} {arm:<3} {100*k/n:5.1f}%  [{lo:4.1f}–{hi:4.1f}]  n={n}")

    print("\n=== 2. Por variante (acerto %) ===")
    for m in modelos:
        for arm in arms:
            if arm not in dados[m]:
                continue
            gr = defaultdict(list)
            for r in dados[m][arm].values():
                gr[r["variante"]].append(r["ok"])
            print(f"{m:<18} {arm:<3} " + " | ".join(f"{v}: {100*sum(x)/len(x):.1f}% (n={len(x)})" for v, x in sorted(gr.items())))

    print("\n=== 2b. Por nível (exploratório; poucos itens por célula) ===")
    for m in modelos:
        for arm in arms:
            if arm not in dados[m]:
                continue
            gr = defaultdict(list)
            for r in dados[m][arm].values():
                gr[(r["variante"], r.get("nivel"))].append(r["ok"])
            print(f"{m:<18} {arm:<3} " + " | ".join(
                f"{v}{nv}: {100*sum(x)/len(x):.0f}% (n={len(x)})" for (v, nv), x in sorted(gr.items(), key=str)))

    print("\n=== 3. Ganho do CoT por modelo (pareado, McNemar exato) ===")
    for m in modelos:
        for d, k in (("D", "K"), ("TD", "TK")):
            if d in dados[m] and k in dados[m]:
                kk, dd = pares(dados, m, k, m, d)
                g, l, p = mcnemar(kk, dd)
                print(f"{m:<18} {k}−{d}: {100*(g-l)/len(kk):+5.1f} pts  ({g} ganhos / {l} perdas, p={p:.3g})")

    print("\n=== 4. Comparação entre modelos, por braço (pareado) ===")
    for arm in arms:
        for m1, m2 in itertools.combinations([m for m in modelos if arm in dados[m]], 2):
            x, y = pares(dados, m1, arm, m2, arm)
            g, l, p = mcnemar(x, y)
            print(f"{arm:<3} {m1} − {m2}: {100*(g-l)/len(x):+5.1f} pts  ({g} / {l}, p={p:.3g})")

    print("\n=== 5. Saúde da medida ===")
    print(f"{'modelo':<18} {'braço':<5} {'sem fim%':>8} {'2ª etapa%':>9} {'sem extr.%':>10} {'tokens':>7}  obs")
    for m in modelos:
        for arm in arms:
            if arm not in dados[m]:
                continue
            rs = list(dados[m][arm].values())
            n = len(rs)
            obs = ""
            if arm == "D":
                obs = f"{100*sum(r['ntok']>15 for r in rs)/n:.0f}% das respostas D com >15 tokens (não é direto?)"
            print(f"{m:<18} {arm:<5} {100*sum(r['finish']=='length' for r in rs)/n:8.0f} "
                  f"{100*sum(r['etapa']==2 for r in rs)/n:9.0f} {100*sum(r['pred'] is None for r in rs)/n:10.0f} "
                  f"{sum(r['ntok'] for r in rs)/n:7.0f}  {obs}")

    try:
        import py3langid as langid
    except ImportError:
        print("\n(py3langid não instalado: pulando a análise de língua do raciocínio)")
        return
    print("\n=== 6. Língua do raciocínio (por frase, py3langid) ===")
    for m in modelos:
        for arm in ("K", "TD", "TK"):
            if arm not in dados[m]:
                continue
            pct, cadeias = [], 0
            for r in dados[m][arm].values():
                fr = [s.strip() for s in re.split(r"[.!?\n]+", raciocinio(r, arm)) if len(s.strip()) >= 25]
                if not fr:
                    continue
                cadeias += 1
                pct.append(sum(langid.classify(s)[0] == "pt" for s in fr) / len(fr))
            if pct:
                print(f"{m:<18} {arm:<3} português: {100*sum(pct)/len(pct):.0f}% das frases | "
                      f"{100*sum(p > 0.5 for p in pct)/len(pct):.0f}% das cadeias | {cadeias} cadeias")


# ------------------------------------------------------------------ gráficos
def cores_modelos(modelos):
    fixas = {"melhorado": "#C0392B", "original": "#2980B9", "melhorado-pt": "#E67E22"}   # estáveis entre execuções
    pal = ["#8E44AD", "#16A085", "#7F8C8D", "#D4AC0D"]
    out, i = {}, 0
    for m in modelos:
        if m.startswith("qwen3"):
            out[m] = "#2E8B57"                 # capacidade geral (verde, como nos slides)
        elif m in fixas:
            out[m] = fixas[m]
        else:
            out[m] = pal[i % len(pal)]
            i += 1
    return out


def cmd_graficos(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dados = carregar(a.nomes)
    if not dados:
        raise SystemExit(f"Nenhum resultado em {OUT}/. Rode 'gerar' primeiro.")
    modelos = sorted(dados, key=lambda m: (not m.startswith("qwen3"), m))
    arms = [x for x in ARMS if any(x in dados[m] for m in modelos)]
    col = cores_modelos(modelos)
    os.makedirs(a.saida, exist_ok=True)
    n_item = max(len(dados[m][x]) for m in modelos for x in dados[m])
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    NOME_ARM = {"D": "D\ndireto", "K": "K\nKojima", "TD": "TD\nraciocínio nativo", "TK": "TK\nnativo + Kojima"}
    NOTA = f"n = {n_item} itens por braço · barras de erro: IC de Wilson 95% · tracejado: acaso (20%)"

    def acc(m, arm):
        rs = list(dados[m][arm].values())
        k, n = sum(r["ok"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        return 100 * k / n, lo, hi

    def pct(m, arm, f):
        rs = list(dados[m][arm].values())
        return 100 * sum(bool(f(r)) for r in rs) / len(rs)

    def salvar(fig, nome, nota=None):
        fig.text(0.01, -0.03, nota or NOTA, fontsize=8.5, color="#666")
        caminho = os.path.join(a.saida, nome)
        fig.savefig(caminho, dpi=a.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("salvo:", caminho)

    def agrupado(ax, eixo_arms, vals, errs=None, fmt="{:.0f}"):
        """vals[m] = lista (um valor por item de eixo_arms, ou None); errs[m] = lista de (baixo, cima)."""
        w = 0.8 / len(modelos)
        for j, m in enumerate(modelos):
            usado = False
            for i, v in enumerate(vals[m]):
                if v is None:
                    continue
                x = i - 0.4 + w * (j + 0.5)
                e = errs[m][i] if errs else None
                ax.bar(x, v, w * 0.92, color=col[m], label=None if usado else m,
                       yerr=None if e is None else [[e[0]], [e[1]]], capsize=3,
                       error_kw=dict(lw=1, ecolor="#333"))
                usado = True
                topo = v + (e[1] if e else 0)
                ax.text(x, topo + 1.2, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(eixo_arms)))

    # ---- 1. acurácia por braço
    fig, ax = plt.subplots(figsize=(10, 5.6))
    vals = {m: [acc(m, x)[0] if x in dados[m] else None for x in arms] for m in modelos}
    errs = {m: [(acc(m, x)[0] - acc(m, x)[1], acc(m, x)[2] - acc(m, x)[0]) if x in dados[m] else None for x in arms]
            for m in modelos}
    agrupado(ax, arms, vals, errs, fmt="{:.0f}%")
    ax.set_xticklabels([NOME_ARM[x] for x in arms])
    ax.axhline(20, ls="--", color="#999", lw=1)
    ax.set_ylim(0, 108)
    ax.set_ylabel("acurácia (%)")
    ax.set_title("Acurácia no MATH-PT por braço", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=len(modelos), loc="upper left", bbox_to_anchor=(0, 1.0))
    salvar(fig, "1_acuracia_por_braco.png")

    # ---- 2. melhor braço de cada modelo (como nos slides 2 e 5)
    linhas = []
    for m in modelos:
        melhor = max((x for x in arms if x in dados[m]), key=lambda x: acc(m, x)[0])
        p, lo, hi = acc(m, melhor)
        linhas.append((p, lo, hi, f"{m} · {melhor}", m))
    linhas.sort()
    fig, ax = plt.subplots(figsize=(9, 0.85 * len(linhas) + 1.8))
    ax.barh(range(len(linhas)), [l[0] for l in linhas], color=[col[l[4]] for l in linhas],
            xerr=[[l[0] - l[1] for l in linhas], [l[2] - l[0] for l in linhas]], capsize=3,
            error_kw=dict(lw=1, ecolor="#333"))
    for i, l in enumerate(linhas):
        ax.text(l[2] + 1.5, i, f"{l[0]:.0f}%", va="center", fontsize=10)
    ax.set_yticks(range(len(linhas)))
    ax.set_yticklabels([l[3] for l in linhas])
    ax.axvline(20, ls="--", color="#999", lw=1)
    ax.set_xlim(0, 105)
    ax.set_xlabel("acurácia (%)")
    ax.set_title("Melhor braço de cada modelo", loc="left", fontweight="bold")
    salvar(fig, "2_melhor_braco.png")

    # ---- 3. ganho do CoT (K−D e TK−TD), pareado
    tipos = [("D", "K"), ("TD", "TK")]
    cor_t = ["#5B7DB1", "#1F3A68"]
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.38
    ymin = ymax = 0
    for t, (d, k) in enumerate(tipos):
        for i, m in enumerate(modelos):
            if d in dados[m] and k in dados[m]:
                kk, dd = pares(dados, m, k, m, d)
                g, l, p = mcnemar(kk, dd)
                v = 100 * (g - l) / len(kk)
                x = i - w / 2 + t * w
                ax.bar(x, v, w * 0.92, color=cor_t[t], label=f"{k} − {d}" if i == 0 else None)
                sig = "*" if p < 0.05 else ""
                ax.text(x, v + (1.5 if v >= 0 else -1.5), f"{v:+.0f}{sig}\n({g}/{l})",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
                ymin, ymax = min(ymin, v), max(ymax, v)
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(range(len(modelos)))
    ax.set_xticklabels(modelos)
    ax.set_ylim(ymin - 14, ymax + 16)
    ax.set_ylabel("ganho do CoT (pontos)")
    ax.set_title("O CoT ajuda? Ganho pareado por item", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    salvar(fig, "3_ganho_cot.png",
           f"n = {n_item} itens · (ganhos/perdas) pareados por item · * = McNemar exato p < 0,05")

    # ---- 4. saúde da medida
    arms_h = [x for x in ("K", "TD", "TK") if x in arms]
    if arms_h:
        paineis = [("Cadeias sem fim (%)", lambda r: r["finish"] == "length"),
                   ("Precisaram da 2ª etapa (%)", lambda r: r["etapa"] == 2),
                   ("Sem resposta extraída (%)", lambda r: r["pred"] is None)]
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
        for ax, (titulo, f) in zip(axs, paineis):
            vals = {m: [pct(m, x, f) if x in dados[m] else None for x in arms_h] for m in modelos}
            agrupado(ax, arms_h, vals, None, fmt="{:.0f}")
            ax.set_xticklabels(arms_h)
            ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold")
        axs[0].set_ylim(0, 108)
        axs[0].legend(frameon=False, loc="upper left")
        axs[0].set_ylabel("% dos itens")
        salvar(fig, "4_saude_da_medida.png", f"n = {n_item} itens por braço")

    # ---- 5. diferenças pareadas entre modelos (floresta)
    linhas = []
    for arm in arms:
        for m1, m2 in itertools.combinations([m for m in modelos if arm in dados[m]], 2):
            x, y = pares(dados, m1, arm, m2, arm)
            g, l, p = mcnemar(x, y)
            n = len(x)
            d = 100 * (g - l) / n
            var = ((g + l) - (g - l) ** 2 / n) / n ** 2
            se = 100 * math.sqrt(max(var, 0))
            linhas.append((f"{arm}:  {m1} − {m2}", d, d - 1.96 * se, d + 1.96 * se, p))
    if linhas:
        fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(linhas) + 2))
        for i, (rot, d, lo, hi, p) in enumerate(linhas):
            sig = p < 0.05
            c = "#C0392B" if sig else "#7F8C8D"
            ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=c, capsize=3, lw=1.3,
                        mfc=c if sig else "white")
            ax.text(1.01, i, f"{d:+.1f}  p={p:.3g}", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        ax.axvline(0, color="#333", lw=1)
        ax.set_yticks(range(len(linhas)))
        ax.set_yticklabels([l[0] for l in linhas])
        ax.invert_yaxis()
        ax.set_xlabel("diferença de acurácia (pontos): primeiro − segundo")
        ax.set_title("Diferenças pareadas entre modelos (IC 95%)", loc="left", fontweight="bold")
        salvar(fig, "5_diferencas_pareadas.png",
               "círculo cheio vermelho: McNemar exato p < 0,05 · vazio cinza: não significativo · IC 95% da diferença pareada")


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gerar")
    g.add_argument("--dados", default="hf", help='"hf" (padrão: baixa o MATH-PT do Hugging Face) ou caminho de um JSONL')
    g.add_argument("--n", type=int, default=200, help="itens (metade de cada variante); 0 = todos os 1.057")
    g.add_argument("--ids", default=None, help="arquivo com os ids (JSON ou um por linha) para usar a MESMA amostra do V11")
    g.add_argument("--seed", type=int, default=3407)
    g.add_argument("--modelo", action="append", default=[], help="nome=caminho_ou_repo (repetível)")
    g.add_argument("--base", action="store_true", help="inclui o Qwen3-8B sem adaptador (referência)")
    g.add_argument("--arms", nargs="+", default=None, choices=list(ARMS))
    g.add_argument("--pt", action="store_true",
                   help='pede raciocínio em português nos braços K, TD e TK; grava como "<nome>-pt"')
    an = sub.add_parser("analisar")
    an.add_argument("--nomes", nargs="+", default=None, help="restringe a análise a estes modelos")
    gr = sub.add_parser("graficos")
    gr.add_argument("--nomes", nargs="+", default=None, help="restringe os gráficos a estes modelos")
    gr.add_argument("--saida", default=os.path.join(OUT, "graficos"))
    gr.add_argument("--dpi", type=int, default=160)
    a = ap.parse_args()
    {"gerar": cmd_gerar, "analisar": cmd_analisar, "graficos": cmd_graficos}[a.cmd](a)


if __name__ == "__main__":
    main()