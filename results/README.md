# Eindresultaten (testset, n = 200)

Totaalscore = fit × plek. Onleesbaar antwoord = −1, "geen" = 0.

| Model | Totaal |
|---|---|
| Basismodel (Qwen2.5-1.5B-Instruct, niet getraind) | −0,112 (55 % leesbaar) |
| Willekeurig, achteraan (baseline) | 0,716 |
| SFT (1,5B, v10.2) | 0,752 |
| SFT + GRPO (1,5B, v10.2) = eindmodel | 0,773 |
| SFT + GRPO (3B, v11) | 0,748 |

## Verschillen met 95 %-betrouwbaarheidsinterval
Gepaarde bootstrap, 10 000 herhalingen op dezelfde 200 testteksten. Interval zonder 0 = significant.

| Vergelijking (A − B) | Δ [95 %-BI] |
|---|---|
| SFT (1,5B) − Basismodel | +0,864 [0,740; 0,991] |
| SFT (1,5B) − Willekeurig, achteraan | +0,036 [−0,009; 0,080] |
| SFT + GRPO (1,5B) − Willekeurig, achteraan | +0,057 [0,015; 0,099] |
|   ↳ enkel fit-score | +0,056 [0,028; 0,087] |
|   ↳ enkel plek-score | +0,009 [−0,029; 0,046] |
| SFT + GRPO (1,5B) − SFT (1,5B) | +0,021 [−0,013; 0,057] |
| SFT + GRPO (3B) − SFT + GRPO (1,5B) | −0,024 [−0,069; 0,019] |
| SFT (3B) − SFT (1,5B) | −0,026 [−0,073; 0,019] |
| SFT + GRPO (3B) − SFT (3B) | +0,023 [−0,006; 0,054] |
| SFT + GRPO (3B) − Willekeurig, achteraan | +0,032 [−0,018; 0,080] |

Let op: de testset is twee keer gebruikt (v11 kwam erna).
