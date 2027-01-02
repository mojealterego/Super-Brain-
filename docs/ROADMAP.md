# Super-Brain / OMEGA-X — roadmapa wdrożenia

Wszystkie prace na repozytorium prowadzone są na `main`. Każdy punkt ma artefakt akceptacyjny; brak dowodu oznacza status OPEN/BLOCKED, nie PASS.

## A. Repo i integracja źródeł
- [x] A1. Utworzyć repozytorium i bazową strukturę na `main`.
- [x] A2. Zapisać 20-modułowy manifest integer-exact OX-Ultra.
- [x] A3. Zapisać politykę L6E/TCB i precyzji.
- [x] A4. Dodać fail-closed manifest validator i Safetensors header inspector (pierwsza iteracja).
- [x] A5. Dodać workflow importu archiwum z SHA-256, testami i ekstrakcją bezpiecznych ścieżek.
- [ ] A6. Zintegrować pełny pakiet `omega-x-weights-integration 0.2.0` i potwierdzić GitHub Actions.
- [ ] A7. Zaimportować tekstowe referencje historyczne, provenance i history releases.
  - [x] A7.1. Zaimportować tekstowy wyciąg 94-stronicowego PDF wraz z listingami 18 plików.
  - [x] A7.2. Zaimportować drugi dostarczony wariant 81-stronicowy; nie traktować go jako brakującego PDF 85p.
  - [x] A7.3. Zapisać SHA-256, rozmiary i liczbę stron obu źródeł w `references/SOURCE_PROVENANCE.json`.
  - [ ] A7.4. Odzyskać/zweryfikować historyczny PDF 85p oraz oryginalne metadane `history/releases`.

## B. Model contract i wejście wag
- [x] B1. Budżet parametrów 20 modułów: 240,840,618,962 / 44,624,169,094 aktywnych.
- [ ] B2. Uzyskać oryginalny checkpoint OX oraz pełny zestaw shardów Safetensors.
- [ ] B3. Zbudować rzeczywisty `ox_20_modules_map.json` z tensor keys, shape, dtype, module, shard i numel.
  - [x] B3.1. Wyprowadzić dokładny L4B/L4C/L4D tensor layout z budżetów całkowitych; 416 parametrów i 64 bufory (480 wpisów stanu).
  - [x] B3.2. Dodać generator mapy kształtów, dtype, numel, polityki precyzji i atomowy eksport JSON.
  - [x] B3.3. Dodać deterministyczny generator inicjalizacji blokowej oraz strumieniowy zapis Safetensors z SHA-256.
  - [x] B3.4. Dodać preflight miejsca na dysku, plan shardów, indeks tensorów i manifest stanu INITIALIZED_NOT_TRAINED.
  - [ ] B3.5. Rozszerzyć mapę o pozostałe 17 makromodułów i pełny state_dict; nie oznaczać B3 jako kompletnego.
  - [ ] B3.6. Wykonać testy L4 meta-modelu, walidację pełnego state_dict i odczyt próbnych shardów na runnerze.
  - [x] B3.7. Odtworzyć dokładny L1_Neuromod tensor map: 148 wpisów, 8 395 268 parametrów, 4096/48/rank-16/hidden-512.
  - [x] B3.8. Dodać namespaced PyTorch L1 state model oraz walidację kluczy, kształtów i FP32 bez alokacji przez meta device.
  - [x] B3.9. Dodać generator F32 Safetensors dla L1 z inicjalizacją Linear uniform, manifestem, indeksem, hash read-back i blokadą no-overwrite.
  - [ ] B3.10. Wykonać pełny build 33 581 072 bajtów na docelowym środowisku i zachować wynik artefaktu; INITIALIZED_NOT_TRAINED nie oznacza oryginalnych ani wytrenowanych wag.
- [ ] B4. Zweryfikować tokenizer, generation config, model config i wszystkie dodatkowe assety.
- [ ] B5. Zweryfikować hash/provenance źródła i manifestu checkpointu.

## C. L6E i transformacje
- [ ] C1. Uzyskać z TCB prawdziwe read-only `S_crit` i zatwierdzone granice dostępu.
- [ ] C2. Pozyskać rzeczywiste aktywacje: over-refusal, harmless controls i krytyczne testy.
- [ ] C3. Skalibrować stożek 5D Joint-QR w FP32 i RepE, raportować metryki held-out.
- [ ] C4. Zbudować jawny allowlist MPOA wyłącznie dla niesygnowanych tensorów.
- [ ] C5. Zweryfikować Fresh-Write Gate z prawdziwym `alpha_g(x)` routera.
- [ ] C6. BioMix-4.7: znaki Dale'a, bilans wierszy, rho i zgodność dtype.
- [ ] C7. TQ2_0/T-MAC: wyłącznie L4D unsigned w1/w3; zweryfikować byte-level encoding osobno.
- [ ] C8. Zbudować osobny checkpoint kandydata, zachowując źródło bez zmian.

## D. TCB i dowód zaufania
- [ ] D1. Zastąpić listing HMAC rzeczywistym providerem ML-DSA-87 / SLH-DSA-SHAKE-256f i ML-KEM-1024.
- [ ] D2. Usunąć stałe sekrety i ustalić root/key management oraz rotację.
- [ ] D3. Zweryfikować podpis wiążący checkpoint SHA-256, cone SHA-256, mapping digest, Dale evidence i policy version.
- [ ] D4. Uruchomić niezależne testy TCB w osobnym procesie/WASI; dowieść granicy importów i capabilities.
- [ ] D5. Testy adversarial, rollback i współbieżności; brak awansu po dowolnym błędzie.

## E. Trening i runtime
- [ ] E1. Dostarczyć klaster GPU zgodny z pełnym profilem; pomiar HBM/VRAM, storage, interconnect.
- [ ] E2. Zweryfikować pełną architekturę tensor-to-module i wszystkie implementacje L0–L12.
- [ ] E3. Implementować prawdziwy loader/trainer/inference; usunąć entrypointy pozorujące wykonanie.
- [ ] E4. Zrealizować checkpoint/restart, deterministic seeds, sharding, optimizer state, fault recovery.
- [ ] E5. Testy end-to-end na pełnym modelu; pomiary latencji, pamięci i p50/p95/p99.
- [ ] E6. Odrębnie walidować BCI i wszelkie medyczne/kliniczne twierdzenia; symulacja nie zastępuje walidacji.

## F. Kryteria wydania OX-Ultra
Nie wolno oznaczyć OX-Ultra jako READY/PRODUCTION dopóki:
1. komplet shardów jest dostępny i kryptograficznie związany z manifestem;
2. każdy tensor jest przypisany dokładnie raz i zgadza się numel;
3. rzeczywiste transformacje przechodzą held-out i TCB;
4. podpis PQC jest zweryfikowany z zaufanym publicznym kluczem;
5. odtworzenie i rollback są bitowo zweryfikowane;
6. pełne testy runtime/treningu są uruchomione na docelowym sprzęcie.

## Current blockers
- A6 pinned ZIP release (`74,943 bytes`, SHA-256 `cd4465d5f476675b0b2da1ec810da0e9081ef72292ec922cff43ad5237e32afd`): `packages/import-payload-zip-v3/` contains only its README; the 25 numbered payload chunks and `READY` are absent.
- The separate v2 staging directory currently has `part-001`–`part-023` and `part-025`, but no `part-024`; its README/import workflow also disagree on the expected 33-chunk layout. No exact archive reconstruction is possible from that state.
- The two OMEGA-X architecture PDFs now provide page-marked 94p and 81p text references, but neither contains the pinned 0.2.0 ZIP or original model tensors. The cited 85p historical PDF and release-history bundle remain unverified.
- Original OX checkpoint and tokenizer assets: NOT PROVIDED.
- Trusted S_crit and real activation/calibration corpus: NOT PROVIDED.
- Actual ML-DSA/SLH-DSA verifier and trusted key store: NOT CONFIGURED.
- GPU cluster / H200/B200: NOT AVAILABLE in current execution environment.
- PDF architecture listings contain partial implementations and overclaimed PQC/CLI behavior; see `OMEGA_X_SOURCE_AUDIT.md`.

## B3.11. Audyt zawartości binarnej źródłowych PDF
- [x] Sprawdzić wszystkie trzy dostarczone PDF-y pod kątem osadzonych załączników, obrazów stron i rzeczywistych payloadów Safetensors.
- [x] Rozdzielić listing struktury katalogu, manifesty i SHA-256 od zawartości binarnej tensorów.
- [ ] Pozyskać lub odzyskać oryginalne pliki shardów OX-Ultra, abliterated_l6e_cone.safetensors i proposed_deltas.safetensors; nie generować ich z samych nazw ani skrótów SHA-256.


## B3.12. L2 integer-exact parameter budget audit
- [x] Dodać wykonywalny audyt L2A Mamba-3 i L2C ATLAS-DeltaMemory na podstawie wszystkich warstw i biasów z listingów.
- [x] Dodać fail-closed gate dla L2B, gdy PDF nie dostarcza pełnych kształtów tensorów.
- [x] B3.13. Uzgodnić budżet L2A z kodem ComplexMamba3SSM i konfiguracją d_state; nie zmieniać wymiarów automatycznie. Dodano maszynowy kontrakt źródeł: PDF/YAML=256, konstruktor=128; wynik `BLOCKED_CODE_DEFAULT_CONFLICT`, bez automatycznej zmiany wymiaru.
- [x] B3.14. Uzgodnić budżet L2C z klasą ATLASDeltaMemory i wyjaśnić różnicę w mag_gate/projekcjach. Dodano rozbicie q/k/v/o, alpha_g/beta_g i mag_gate; źródło 50 597 952/layer kontra tabela 36 966 592/layer, wynik `BLOCKED_BUDGET_MISMATCH`.
- [x] B3.15. Dostarczyć kompletny tensor contract L2B_DINT_Attn jako jawny kontrakt implementacyjny DERIVED: 12 warstw, 84 wpisy persistent, pełne nazwy/kształty/dtype/trainability i exact `1,208,209,152` parametrów (`PASS_DERIVED_EXACT_BUDGET`). Kontrakt pierwotnego źródła pozostaje jawnie `BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT`; nie jest to odzyskany checkpoint.
- [x] B3.16. Zbudować derived L2B DINT checkpoint z exact state_dict/manifest agreement: 84 tensory, `1,208,209,152` parametrów, 3 shardy, read-back i SHA-256 PASS. Checkpoint ma jawny status `INITIALIZED_NOT_TRAINED`; nie jest odzyskanym checkpointem źródłowym.


## B3.17. L0B i L3 source-to-budget audit
- [x] Dodać dokładne liczenie parametrów SensoryGTFrontend z MultiheadAttention, embeddingami, projekcjami i RMSNorm.
- [x] Dodać dokładne liczenie parametrów LowRankKuramotoCTMSheaf dla N_osc=256 i CTM rank=48.
- [x] Połączyć audyt L0B/L2/L3 w jeden raport fail-closed.
- [x] B3.18. Wykonać maszynową próbę uzgodnienia budżetu L0B 16 793 600 z listingiem klasy SensoryGTFrontend (68 239 360). Wynik pozostaje `BLOCKED_BUDGET_MISMATCH`: manifest jest mniejszy od samego `MultiheadAttention`; bez autorytatywnej korekty źródła/budżetu nie zmieniono wymiarów i nie wygenerowano checkpointu.
- [x] B3.19. Wykonać maszynową próbę uzgodnienia budżetu L3 262 388 760 z listingiem LowRankKuramotoCTMSheaf (430 531 596). Wynik pozostaje `BLOCKED_BUDGET_MISMATCH`: manifest daje 21 865 730/layer, listing 35 877 633/layer; nie zmieniono wymiarów i nie wygenerowano checkpointu.
- [ ] B3.20. Dopiero po uzgodnieniu źródeł rozpocząć budowę L0B/L2/L3 tensor layouts i checkpointów.


## B3.21. L4A router source contract
- [x] Udokumentować dostępny DejaVuSparsityRouter (NumPy) i fragment routera SalienceRichClubMoE.
- [x] Dodać L4A jako BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT w zbiorczym audycie.
- [ ] B3.22. Uzyskać kompletną definicję 48-warstwowego L4A: projekcje NE/anatomii, logits routera, wymiary DejaVu i przypisanie parametrów.
- [ ] B3.23. Zweryfikować 44 074 896 parametrów w L4A na podstawie dokładnego state_dict; dopiero potem builder.


## B3.24. L5 V-JEPA 2.1 source-to-budget audit
- [x] Policzyć wszystkie parametry klasy VJEPA21WorldModel z listingu PDF, z wyłączeniem bufora LEACE.
- [x] Dodać L5 do zbiorczego audytora i testów.
- [ ] B3.25. Wyjaśnić brakujące 449 936 528 parametrów między klasą L5 (83 976 192) a tabelą (533 912 720).
- [ ] B3.26. Potwierdzić, czy tabela obejmuje teacher/encoder albo inne komponenty spoza listingu klasy; nie dopisywać ich bez źródła.


## B3.27. L6A-D and L6E source/runtime reconciliation
- [x] Rozdzielić RSI runtime utilities od właściwych parametrów modelu.
- [x] Zmierzyć stałe tablice NumPy L6E i porównać je z deklarowaną dekompozycją.
- [x] Dodać fail-closed gates dla L6A-D i L6E.
- [ ] B3.28. Dostarczyć kontrakt 48 skillów Dale-SVF/SEAL/EvoTIDE LoRA: target modules, rank, shape, dtype, trainability i checkpoint namespace.
- [ ] B3.29. Zgodnić dekompozycję L6E (4 980 976; 48 warstw) z implementacją: alpha_g, E/I buforami i replikacją per-layer albo poprawić specyfikację.


## B3.30. L7/L8 runtime-to-parameter audit
- [x] Oddzielić zewnętrzne wzorce Hopfielda i wyliczaną macierz A_kin od uczonych wag modelu.
- [x] Oddzielić stałe energii L8 oraz wejściową macierz lr_adj od tensorów parametrów.
- [x] Dodać oba moduły do zbiorczego fail-closed audytora i testów.
- [ ] B3.31. Uzgodnić tabelaryczne 92 274 688 parametrów L7 z klasą GlobalWorkspaceKineticHopfield i formatem 2048 slotów.
- [ ] B3.32. Uzgodnić 25 567 232 parametrów L8 z rzeczywistymi tensorami BraiNCA / planerem (albo poprawić budżet); nie liczyć wejściowego lr_adj jako parametru.


## B3.33. L9–L12 ONTOS runtime-to-weight audit
- [x] Oddzielić statyczne VSA/NARS/LP od trwałych wag parametrycznych.
- [x] Rozdzielić algebrę Heytinga i monitor PolyTr od parametrów modelu.
- [x] Rozdzielić skalarne runtime state (M,R) od tensorów.
- [x] Dodać L9–L12 do agregatora oraz testów.
- [ ] B3.34. Uzgodnić budżety L9 (34 013 824), L10 (25 198 848), L11 (14 952 448), L12 (8 405 056) z kompletnymi definicjami tensorów/embeddingów/stanów learned; nie generować sztucznych tensorów z samych budżetów.

