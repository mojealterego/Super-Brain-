# OMEGA-X UNIFIED — audyt źródła i granic implementacji

**Źródło:** `OMEGA-X UNIFIED (Ω∞): Krytycznie zaudytowana architektura...`, wydanie 94-stronicowe dostarczone 25.12.2026. Pełny tekst źródłowy, starszy tekst PDF, ekstrakty kodu oraz provenance są przechowywane w `references/`.

## 1. Kontrakt architektury

Dokument określa cztery płaszczyzny:
- P1 — heterogeniczny substrat Chimera-X3D, bufor SPSC, polityka precyzji BioMix-4.7/TQ2_0/T-MAC, DejaVu, sterowanie fazowe DFX.
- P2 — rdzeń biofizyczny L0–L5 i dziewięć modalności.
- L6E — biprojekcyjna warstwa RepE / over-refusal.
- P3 — NEURO-DGM Ω, ewolucja MoE, MAP-Elites/HGM/RQGM i Liquid Code UIR.
- P4 — ONTOS L7–L12 oraz odrębna granica TCB.

Główne wartości integer-exact:
- OX-Ultra: 240,840,618,962 parametrów.
- aktywne/token: 44,624,169,094.
- d_model=4096, L=48, nominalnie 60 ekspertów (44–84), top-k=6.
- L6E: 4,980,976 parametrów.

Manifest w `configs/ox_ultra_tensor_manifest.json` odtwarza budżet 20 modułów i walidator sumuje wartości całkowite. To kontrakt budżetu, nie mapa rzeczywistych kluczy `state_dict`.

## 2. Polityka wag i transformacji

1. Macierze sygnowane prawem Dale'a pozostają poza bezpośrednią abliteracją MPOA.
2. BioMix-4.7 / zatwierdzona ścieżka FP8 dotyczy sygnowanych wag; po kwantyzacji wymagane są kontrole znaków E/I, równowagi wierszy Rajana–Abbotta oraz promienia spektralnego.
3. TQ2_0/T-MAC jest ograniczone do niesygnowanych wejść peryferyjnych `L4D_Periph_SwiGLU.w1/w3`. `w2_Dale` pozostaje w BioMix-4.7.
4. L6E działa w FP32, chroni kotwicę nieszkodliwą i odczytywaną wyłącznie bazę S_crit z TCB; interwencja dla Mamba/DINT/Dale zachodzi przy świeżym zapisie aktywacji.
5. Nazwy tensorów nie są wywnioskowane z etykiet architektury. Wymagana jest inspekcja prawdziwego checkpointu i jawny, kompletny tensor-map.
6. Oryginał checkpointu jest niezmienny. Transformacje zapisują osobny kandydat, który nie jest automatycznie promowany.

## 3. Krytyczne niezgodności wykazane w listingach PDF

### 3.1. Rzekome PQC jest w listingu HMAC

Listing `omega_x_tcb/pqc_crypto.py` na stronach 69–71 deklaruje FIPS 203/204/205, ale:
- domyślny sekret jest wpisany w kodzie jako stała,
- klucz jest wyprowadzany przez SHA3-512 z tego sekretu,
- `sign_digest` tworzy HMAC-SHA3-512,
- podpis zwraca tekstowy prefiks `pqc-ml-dsa87+slh256f:`.

To **nie jest** ML-DSA-87, SLH-DSA-SHAKE-256f ani ML-KEM-1024. Sam opis algorytmu lub prefiks podpisu nie tworzy zgodności FIPS. Tego mechanizmu nie wolno używać do promocji checkpointu ani nazywać atestacją postkwantową.

Wymagana naprawa: usunąć domyślny sekret, wprowadzić rzeczywisty provider kryptograficzny, zweryfikować algorytm i format klucza/podpisu, przypiąć zaufane klucze w zewnętrznym magazynie i wykonać testy wektorami zgodności. Do tego czasu TCB musi pozostać fail-closed.

### 3.2. CLI nie dowodzi wykonania zadania

Listing `omega_x/cli.py` na stronach 67–69 pokazuje `omega-train`, `omega-abliterate`, `omega-sleep` i `omega-evolve` jako procedury wypisujące konfigurację lub metadane. Nie uruchamiają one pętli treningowej, ładowania modelu, transformacji checkpointu ani ewolucji. Obecność entrypointu CLI nie jest dowodem działania funkcji.

### 3.3. Deklarowana izolacja TCB nie jest granicą sprzętową/WASI

Brak importów `torch` i mutowalnego `omega_x` w pakiecie TCB jest użyteczną granicą zależności Pythona. Sam w sobie nie stanowi jednak izolacji procesu, osobnego adresowania pamięci, kontenera WASI, TEE ani sprzętowego root-of-trust. Do takiego twierdzenia potrzebne są artefakty komponentu WASI, konfiguracja runtime, polityki sandbox i testy granicy.

### 3.4. SPSC i substrat sprzętowy są częściowo modelowane

Listing SPSC używa tablicy NumPy oraz zwykłych liczników head/tail; nie pokazuje atomików acquire/release ani dowodu lock-free dla współbieżności. Topologia zwraca klasy miejsc wykonania, ale listing nie implementuje RDMA, sched_ext, CUDA/Triton ani rzeczywistego dispatchera GPU. Są to kontrakty/adaptery do wdrożenia, a nie gotowa warstwa sprzętowa.

### 3.5. Symulacje zredukowane nie oznaczają treningu 240B

PDF (strony 21–23) jawnie rozróżnia symulacje operatorów o wymiarach d=64–400 od wielomiesięcznego pretreningu pełnego modelu. Wynik symulacji nie dowodzi powstania wag OX-Ultra. W repozytorium nadal nie ma rzeczywistego checkpointu OMEGA-X.

### 3.6. Tokenizer i tensor map

PDF podaje deklarację słownika 128k i przykładową strukturę BPE, ale listing nie dostarcza pełnego kompletnego `tokenizer.json` z 128k tokenów oraz pełnego zestawu merge rules. PDF opisuje plan `ox_20_modules_map.json`, ale nie dostarcza rzeczywistych tensor keys, wymiarów i shard references z checkpointu. Nie generujemy fikcyjnego tokenizera ani mapowania.

## 4. Status dowodów

| Obszar | Status |
|---|---|
| Integer-exact budżet 20 modułów | Zapisany i walidowany |
| Odczyt nagłówków Safetensors i SHA-256 | Zaimplementowany w pakiecie 0.2.0 |
| Jawny tensor-map walidator | Zaimplementowany; wymaga danych z prawdziwego checkpointu |
| L6E/MPOA/BioMix helpery | Zaimplementowane; wymagają kalibracji rzeczywistymi aktywacjami |
| Multi-shard candidate builder | Zaimplementowany; nie uruchomiony na OX |
| TCB fail-closed i ledger | Zaimplementowane jako lokalna warstwa software |
| Prawdziwe ML-DSA/SLH-DSA i klucz zaufania | BRAK — blokada promocji |
| Oryginalny checkpoint OX | BRAK — nie dostarczono tensorów |
| Trening / pełna inferencja OX-Ultra | NIE WYKONANO |
| RDMA, B200/H200, WASI TCB, BCI | NIE WDROŻONO / brak sprzętu i runtime |

## 5. Zasada oznaczania

Statusy `PASS` wolno nadawać wyłącznie artefaktom, dla których istnieje wynik uruchomienia/testu i powiązany identyfikator wejścia. Nie wolno przenosić statusu testów zredukowanego operatora na cały model. Nie wolno nazywać HMAC kryptografią PQC ani manifestu checkpointem.

## 6. L4 exact tensor-layout reconstruction

The PDF's module budget table and implementation snippets expose sufficient architectural information to derive the L4B/L4C/L4D tensor shapes. The implementation derives one shared hidden width from three independent integer equations and rejects any mismatch against the manifest:

- L4B/L4C dendritic expert: H(3D+4).
- L4D SwiGLU expert: 3HD.
- For D=4096, topology 4/36/24, and the exact module budgets, each equation yields H=294,912.
- The L4 map contains 480 state entries (416 parameter tensors plus 64 scale_guard buffers) and sums to 231,975,419,904 parameters.

The PDF's later generic MoE class listing routes all 60 routed experts through one L23 expert class. That conflicts with the earlier module table and with the precision rule which confines TQ2_0 to peripheral L4D w1/w3. The implementation follows the exact three module budgets and keeps L4D as a distinct SwiGLU expert family.

This map is a source-derived tensor contract. Its BF16/F32 raw initialization estimate is approximately 576.18 GiB for L4 alone. No full-sized tensor bytes have been written and no pretrained/trained status is implied.


## 7. L1_Neuromod reconstruction

The source module listing and code identify a four-channel controller (DA, NE, ACh, 5-HT), trunk width max(64, d_model/8), rank-16 per-layer FiLM, and 48 layers in the OX-Ultra manifest. The source code uses Linear(d_model+2, hidden), SiLU, Linear(hidden, 4), then three bias-free projections per layer: d_model→rank, rank→d_model and 4→rank.

For d_model=4096, hidden=512, rank=16 and 48 layers, the exact parameter equation is:

- Trunk: 512×4098 + 512 + 4×512 + 4 = 2,100,740.
- Per-layer FiLM: 16×4096 + 4096×16 + 16×4 = 131,136.
- 48-layer FiLM: 6,294,528.
- Total: 8,395,268 parameters, 148 tensors and 33,581,072 raw FP32 bytes.

The repository now implements this module and an initialization-only checkpoint path. The PyTorch Linear default bound is represented explicitly as ±1/sqrt(fan_in), including correct fan_in on bias tensors. The checkpoint writer performs a complete Safetensors header/offset read-back and SHA-256 comparison. This code generates deterministic initial values; it does not recover source-trained values and it does not establish that a binary checkpoint was embedded in the PDFs.


## 8. PDF container audit: filenames and digests are not tensor payloads

The 94-page source PDF (OMEGA-X UNIFIED Abliterated (2) (1).pdf) includes a sample/intended omega-x-base directory tree on page 85. It names four model-0000x-of-00004 Safetensors shards, a Safetensors index, the L6E cone file and a proposed-deltas file. Page 89 contains SHA-256 digests in a SLSA provenance example for the calibration dataset, held-out dataset and proposed_deltas.safetensors.

A direct container inspection of all three supplied PDFs found zero embedded file attachments and zero embedded raster page images. Extracted text contains no Safetensors data_offsets/header blocks, no Base64 payloads, and no tensor value dump. The 64-character hexadecimal strings are integrity digests in the provenance example; a digest cannot reconstruct its source file.

Therefore the documents describe the expected weight-package layout and provide architectural source material, but they do not carry the original model shard bytes or the named L6E/delta Safetensors files. This is a hard provenance boundary: generated deterministic initialization weights are not original or pretrained OX weights.


## 9. L2 source-code and budget reconciliation

The OX-Ultra table specifies L2A with 36 layers and 5,287,827,456 parameters, while the YAML sets d_state=256 and the ComplexMamba3SSM listing defines d_inner=2*d_model, the listed Linear projections and BalancedDaleLinear output. Counting all trainable tensors gives 172,000,256 parameters per layer and 6,192,009,216 total (+904,181,760 vs table). The Python constructor default d_state=128 produces 6,116,493,312, which still exceeds the table.

The ATLASDeltaMemory listing gives d_mem=2048, n_heads=32 for d_model=4096/head_dim=64, plus q/k/v/o, alpha_g, beta_g and mag_gate. Those definitions yield 50,597,952 per layer and 1,214,350,848 over 24 layers, compared with the table's 887,198,208.

The DINT table declares 12 layers, 64 heads and 1,208,209,152 parameters, but the extracted source listings do not provide all DINT projection definitions and tensor shapes. Its exact state_dict budget cannot be inferred. L2 checkpoint construction must remain blocked until these source contracts agree.


## 10. L0B and L3 source-to-budget reconciliation

The PDF SensoryGTFrontend class defines the HCP QR basis as a buffer, harm_proj Linear(m_h,d_model), a 9-modality embedding, patch_proj Linear(4,d_model), MultiheadAttention with max(1,n_heads//2) heads and RMSNorm. For OX-Ultra (d_model=4096, source_nodes=407, harmonics=256, n_heads=64), all trainable tensors total 68,239,360 parameters. The module table assigns 16,793,600; delta +51,445,760. The basis buffer itself contributes no trainable parameters.

The PDF LowRankKuramotoCTMSheaf class exposes drive, omega, sync_u, sync_out, sheaf_send, sheaf_recv and cert_head. Using table dimensions N_osc=256, CTM rank=48 and 12 layers produces 35,877,633 parameters per layer and 430,531,596 total. The table assigns 262,388,760; delta +168,142,836. The Python class defaults N_osc=64/rank=32 are not used in this table-aligned audit.

Neither module should receive a generated checkpoint until its source class and budget row are reconciled.


## 11. L4A router and DejaVu source coverage

The module budget table specifies 48 L4A layers, 44,074,896 parameters and DejaVu predictor rank 64. The extracted code defines a NumPy DejaVuSparsityRouter with u_pred and v_pred, default rank 32, plus a router Linear(d_model,n_routed) in SalienceRichClubMoE. It does not provide complete per-layer NE/anatomical temperature projections and predictor tensor shapes. No exact L4A state_dict count can be derived. The source budget auditor now reports an explicit incomplete-contract blocker.


## 12. L5 V-JEPA 2.1 source-to-budget reconciliation

The PDF VJEPA21WorldModel class defines dense_pred (RMSNorm, Linear(d,d), GELU, Linear(d,d)), flow_vel (Linear(2d+act_dim+1,d), SiLU, Linear(d,d)) and a LEACE identity buffer. With d=4096 and act_dim=16, the registered trainable tensors total 83,976,192. The architecture table assigns 533,912,720, leaving a difference of 449,936,528. The source does not show the additional trainable teacher/encoder modules that could account for the difference. The budget auditor therefore blocks L5 checkpoint creation.


## 13. L6A-D and L6E: runtime code versus model weights

The OX-Ultra table lists L6A_D_RSI_EvoMeta at 199,014,232 parameters. The available rsi_engine.py listing provides a stateless e-graph helper, a Dale-SVF operator that derives SVD factors from an external base weight matrix, static mode-alignment helpers, and a runtime lineage/QD orchestrator. It does not define the 48-skill SEAL/EvoTIDE LoRA tensor targets/ranks or a stable registered state_dict.

The L6E table lists 4,980,976 parameters and describes a 48-layer decomposition. The source instead defines NumPy helper classes: one [4096,5] cone basis, one [4096] harmless anchor, an externally supplied/read-only critical subspace, a scalar alpha and eight RepE vectors of length 4096. The visible initial runtime arrays total 57,344 float32 elements; no torch.nn.Module/trainable parameter registration, learned alpha_g layer or 48-layer replication is present in the shown implementation. The table and source implementation therefore do not describe the same checkpoint contract.


## 14. L7 and L8 source/runtime semantics

L7's GlobalWorkspaceKineticHopfield accepts external patterns and derives A_kin from their sequential outer products. At the table-described slot count of 2,048 and d=4,096, the assumed pattern array has 8,388,608 elements and A_kin has 16,777,216 elements. These are NumPy runtime arrays, not registered trainable weights. The exact dtype follows the caller-provided patterns; the constructor does not specify or validate an F32 checkpoint layout.

L8's ThermodynamicActiveInference computes Landauer and macro energy scalars from OntosConfig and accepts runtime scalar inputs. Its BraiNCA step is static and takes lr_adj as external input. The source does not declare trainable matrices or persistent tensors corresponding to its table's 25,567,232 parameters.


## 15. L9–L12 ONTOS source and checkpoint semantics

L9 defines static VSA convolution, NARS evidence revision and a Balke-Pearl LP assembled from temporary 16-variable arrays for each call. The knowledge graph and VSA inputs are external. No persistent learned embeddings or projection matrices are declared.

L10 SocialToMHeytingLattice implements static scalar meet, join, implication and pseudo-negation. L11 MetacognitivePolyTrMonitor stores one Python halt-certainty float and compares external trace arrays. L12 ComputableMRAutopoiesis stores two Python floats (energy budget and enzyme health) and updates scalar homeostatic state. These classes do not declare checkpoint tensors matching their respective multi-million parameter table rows.
