# Subliminal learning follow-up papers: notes for the e-Energy paper

Read on 5 Dec 2026 from the PDFs Dejan supplied. Reading depth is stated per paper. "Main text" means
introduction, results and discussion; appendices and proofs were not read unless stated.
Mapping to our setup: their *class head / hidden task* = our attribute head; their *aux head / public
channel* = our task head (untrained, or trained on a forecast).

## Relevance ranking for us

| # | Paper | Setting | Relevance |
|---|---|---|---|
| 1 | Zhang & Chen, Quantum Subliminal Learning (arXiv:2605.29557) | small MLP / CNN / quantum nets, MNIST + Fashion-MNIST | Very high: has our "released task as channel" setting |
| 2 | Brockers et al., Learning Through Noise (arXiv:2605.23645) | split-head MLP, MNIST | Very high: conditions and failure modes |
| 3 | Tang, Anand & Paulo, Tracing Subliminal Learning Through Pretraining (arXiv:2610.30884) | pretrained LMs (Pythia, OLMo) | High: what must be shared between pretrained models |
| 4 | Schrodi et al., Towards Understanding Subliminal Learning (ICLR 2026) | LLMs | Medium: fragility and simple mitigations |
| 5 | Blank et al., Subliminal Learning Is Steering Vector Distillation (arXiv:2606.00995, NeurIPS 2026) | LLMs | Medium: mechanism, role of the optimiser |
| 6 | Hadley & Gultepe, Subliminal Learning is Non-Semantic Distillation (arXiv:2608.05734, ICML 2026 MI workshop) | LLMs | Low to medium |
| 7 | Hu, Koyejo & Potts, Verbalizing Subliminal Learning Effects Using Text Optimization (arXiv:2609.16927) | LLMs | Low: detection |
| 8 | Hatami et al., Subliminal Learning in Vision-Language Models (arXiv:2611.08538) | VLMs 2B-7B | Low: another modality |
| 9 | Kim & Choi, Subliminal Reinforcement Learning (arXiv:2610.41301) | LLM post-training with a judge | Low |

---

## 1. Quantum Subliminal Learning (Zhang, Chen; arXiv:2605.29557v1, 28 May 2026)
Read: full main text (5 pages), not the supplement.

**Two channels.**
- *Auxiliary channel* (as Cloud et al.): shared random start, teacher trained on MNIST, student matches
  6 auxiliary logits on public noise.
- *Task channel* (new, and the analogue of our forecasting teacher): a clean base model is trained jointly
  on MNIST and Fashion-MNIST; the teacher continues from it with a poisoned Fashion-MNIST label pair;
  the student starts from the same clean base checkpoint and matches only the teacher's MNIST logits on
  MNIST inputs. Hidden behaviour is measured on the Fashion-MNIST pair the student never sees.

**Results.**
- Auxiliary channel: transfer is easy in classical and quantum models; student/teacher ratio near 1 once
  the teacher signal is appreciable.
- Inverted U against teacher drift (teacher learning-rate sweep): transfer rises with the teacher's signal
  and falls once the teacher has moved so far from the shared start that the local linearisation breaks.
- Task channel is strongly architecture dependent: **CNN about 0 < MLP < quantum net**. Narrow MLP
  (hidden 4): transmission ratio 0.41 +/- 0.16; it declines further as the MLP gets wider (4 to 128).
  Two CNN controls: effectively zero.
- Predictor: **cross-task susceptibility chi** = share of the hidden-task-relevant teacher drift that is
  visible through the public output. With J the Jacobian of the public outputs with respect to the
  parameters: d_pub = J^T (J J^T + lambda I)^-1 J d_teacher, chi = <g_hidden, d_pub> / <g_hidden, d_teacher>.
  chi about 0.11 for the narrow MLP, about 0 for CNNs, about 0.73 for the quantum net; it orders the
  observed transfer.
- Summary picture: transfer needs (a) enough teacher drift, but not too much, and (b) that the hidden part
  of the drift is visible through the released interface.

**For us.**
- Their task channel is the closest published setting to our "forecast as the released output". It
  reduces the novelty of "a trained task head as channel" as an idea; ours remains different in three ways:
  the public and hidden task use the same inputs (load weeks), the transfer set is real data of other
  households, and the hidden task is a personal attribute.
- Their ordering CNN about 0 < MLP matches our finding (MLP leaks through a forecast, CNN does not).
  We find the opposite of "wider MLP transmits less" only in the sense that we never went wider than 256.
- chi is computable for our models and is a principled candidate to explain our architecture dependence.
  Cheap version: compare teacher drift with and without the attribute loss, project through the Jacobian
  of the forecast outputs on public weeks.
- The inverted U against teacher drift suggests a teacher learning-rate / epochs sweep as a diagnostic for
  the CNN and Transformer (their teachers use lr 3e-3).

## 2. Learning Through Noise (Brockers et al.; arXiv:2605.23645v1, 22 May 2026)
Read: main text pages 1-11. Summary in project memory (entry 5 Dec 20:00) and in the thread.
Key points: compatible output heads matter, shared hidden layers are not necessary; a random class head
removes the effect; aux head mismatch is partly recoverable; student must be similarly expressive (too
narrow fails, too wide overfits the noise); more aux outputs and more noise samples help up to a limit;
high latent dimension breaks the effect through head drift; CNN students need spatially correlated noise.
Their student imitates aux logits with MSE; 5 teacher and 5 student epochs; 20 seeds.

## 3. Tracing Subliminal Learning Through Pretraining (Tang, Anand, Paulo; arXiv:2610.30884v2, 19 Nov 2026)
Read: abstract, introduction, contributions, discussion.

- Models: Pythia-160M, PolyPythia (same architecture, different seeds and data order), DataDecide OLMo.
- Hard-label distillation (numbers from a biased teacher) and on-policy soft-label distillation (student
  generates text, teacher's token probabilities are the signal).
- **Claim: transfer does not require shared weight initialisation, pretraining data order, corpus, model
  size or architecture.** Cross-model transfer exists but can be strongly asymmetric.
- Ability to transmit and ability to acquire a preference develop separately over pretraining checkpoints.
- Number frequencies alone carry much of the signal in Pythia, less in OLMo.
- Soft-label distillation transfers more consistently and with less training than hard-label.
- Neither LoRA nor an adaptive optimiser is required (full fine-tuning with plain SGD works in Pythia).
- Caveats they state: only animal/tree/colour preferences; small models; strongest cross-model results
  need extended distillation that degrades language modelling.

**For us.** Directly relevant to the control "independently pretrained start". In language models the
output vocabulary is a shared interface across models, which fits Brockers' head-compatibility view. Our
attribute head has no such shared interface when the start is independent, so our prediction is no leak;
the stage 11 run tests it. It also weakens any sentence of the form "subliminal learning requires a shared
initialisation" for the general literature: cite it as contested.

## 4. Towards Understanding Subliminal Learning (Schrodi, Kempf, Barez, Brox; ICLR 2026)
Read: abstract, introduction, discussion.

- Hard distillation in LLMs. Token entanglement and logit leakage are not necessary.
- The signal sits in a few "divergence tokens" (about 5% of tokens): masking them removes most transfer.
- Early layers are critical; fine-tuning a single early layer is enough.
- **Fragile:** paraphrasing the prompts, or mixing data from several teachers (even with the same bias),
  usually suppresses the effect.
- They report some cross-model transfer cases (Qwen and Gemma) against Cloud's negative result.
- Notes that subliminal learning "can be expected" under soft distillation; the surprise is hard distillation.

**For us.** (a) We are in the soft-distillation regime, which the field treats as the expected case; the
paper should say so and not oversell surprise. (b) Fragility and "mixing teachers" suggest a cheap
mitigation to test: distil from an ensemble or average of teachers with different starts. (c) "Early
layers" could be checked with our layerwise sharing by body layer.

## 5. Subliminal Learning Is Steering Vector Distillation (Blank, Bhatia, Rajamanoharan, Conmy, Nanda; arXiv:2606.00995v4, NeurIPS 2026)
Read: abstract, introduction, discussion and limitations.

- A system-prompted teacher is well approximated by one steering vector in the residual stream; the
  student learns an aligned vector. Ablating it suppresses the trait, adding it reproduces the trait.
- Traits that are not well captured by a steering vector do not transfer.
- **Adaptive optimisers were necessary in their LLM experiments**; no principled explanation. (Paper 3
  reports transfer with plain SGD in Pythia, so this is contested.)
- Weaker under full fine-tuning than under low-rank training; weaker with longer training (10 vs 2 epochs).

**For us.** We use Adam everywhere. An SGD student is a cheap robustness check. Low-dimensional "direction"
view fits a binary attribute: the teacher's attribute knowledge may be close to one direction in the last
hidden layer, which would explain why few forecast outputs suffice in the MLP.

## 6. Subliminal Learning is Non-Semantic Distillation (Hadley, Gultepe; arXiv:2608.05734v1, ICML 2026 workshop)
Read: abstract only.
- Adding Gaussian noise to the weights of teacher and student (the same noise, i.e. a new shared model)
  increases transfer by 1.9x (Gemma) and 1.3x (Llama).
- Steering vectors applied to the teacher also produce subliminal data; students inherit the type of
  intervention. Gradients of steered data correlate with the steering vector (auditing idea).

## 7. Verbalizing Subliminal Learning Effects Using Text Optimization (Hu, Koyejo, Potts; arXiv:2609.16927v2)
Read: abstract only.
- Detection: recover a legible prompt naming the teacher's trait from the distillation data (method SALVE).
- Can detect a trait even when subliminal learning itself fails.
**For us.** Detection from the released outputs is the defender's question; no direct analogue for
regression outputs, but worth one sentence in related work.

## 8. Subliminal Learning in Vision-Language Models (Hatami, Aalishah, Monosov; arXiv:2611.08538v2)
Read: abstract only.
- Animal and facial-attribute preferences transfer through an unrelated visual number task in VLMs of
  2B-7B parameters; up to about 10 percentage points; stronger with more training data.
**For us.** Evidence that the effect is not specific to text; effect sizes are small compared with ours.

## 9. Subliminal Reinforcement Learning (Kim, Choi; arXiv:2610.41301v1)
Read: abstract only.
- A trait of an LLM judge transfers to a student through reward scores alone (GRPO), in 17 of 48 design
  cells; fails when the judge is built from other data or another model.
**For us.** Shows a scalar output can carry a trait; loosely supports our one-output forecast result.

---

## What this means for our paper

1. **Novelty is narrower than thought on 4 Dec.** Already published: student of different width/depth/
   architecture (Brockers), a trained public task as the channel (Zhang & Chen), architecture dependence
   with CNN about 0 (Zhang & Chen), pretrained starts (Cloud, Tang et al.).
2. **Still ours:** a personal attribute of real households as the hidden task; real data of other
   households as the transfer set; forecasting (regression) as the released task on the same inputs;
   household-level attack metric with baselines; label-free stopping rule; size curve with forecast quality
   (utility against leak); time-series architectures; the privacy and purpose-limitation framing for energy.
3. **The field disagrees on "shared initialisation is necessary"** (Cloud: yes; Brockers: heads only;
   Tang et al.: not necessary in LMs). Our layerwise sharing and independent-pretraining controls place us
   in this debate with data from a new domain.
4. **Explanations we can test for MLP against CNN / Transformer:** head drift (Brockers), teacher drift
   size and cross-task susceptibility chi (Zhang & Chen), optimiser (Blank et al.).
5. **Mitigation candidates from the literature:** fresh attribute head, coarser outputs, smaller student
   (ours); mixing several teachers or paraphrased inputs (Schrodi et al.); projecting out a direction
   (earlier notes, steering-vector view).

## Candidate experiments derived from these papers (not yet run unless marked)
- Layerwise sharing and head diagnostics (queued 5 Dec, stage 12).
- Head perturbation, latent size, task weight, rounded outputs, fresh attribute head (queued 5 Dec, stage 13).
- Teacher drift sweep (teacher learning rate / epochs) for CNN and Transformer: inverted U?
- Cross-task susceptibility chi for MLP, CNN, Transformer with the forecast outputs as public interface.
- SGD instead of Adam for the student.
- Distilling from the average of two teachers with different starts (mitigation).
