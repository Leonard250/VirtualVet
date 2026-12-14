%!pip -q install -U transformers accelerate
import torch, math
from transformers import AutoTokenizer, AutoModelForCausalLM

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model

def encode(tok, model, text):
    # Goldfish models were trained with [CLS] (= BOS) prepended
    start = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    ids = tok(text, add_special_tokens=False).input_ids[:511]
    return torch.tensor([[start] + ids], device=model.device)

@torch.no_grad()
def bits_per_byte(tok, model, text):
    x = encode(tok, model, text)
    loss = model(x, labels=x).loss.item()          # mean nats per predicted token
    n_bytes = len(tok.decode(x[0, 1:]).encode("utf-8"))
    return loss * (x.shape[1] - 1) / math.log(2) / n_bytes

kin_tok, kin_model = load("goldfish-models/kin_latn_full")
run_tok, run_model = load("goldfish-models/run_latn_full")

# 1) Generation test
x = encode(kin_tok, kin_model, "Mu Rwanda, abana")
out = kin_model.generate(x, max_new_tokens=40, do_sample=True, top_p=0.9, temperature=0.8,
                         pad_token_id=kin_tok.eos_token_id)
print(kin_tok.decode(out[0][1:], skip_special_tokens=True))

# 2) Mini sister-language test: each model on both languages (lower = better)
sentences = {
    "kin": "Ndashaka kujya ku isoko kugura ibitoki n'ibishyimbo.",
    "run": "Ndashaka kuja ku isoko kugura ibitoke n'ibiharage.",
}
for lang, s in sentences.items():
    print(f"{lang} sentence | kin model: {bits_per_byte(kin_tok, kin_model, s):.3f} "
          f"| run model: {bits_per_byte(run_tok, run_model, s):.3f}")