# Paper 2 findings (PrimeVul v0.1 paired, Joern 0.2.5 as bundled with ReVeal)

## Setup and reproducibility
F1. ReVeal bundles Joern 0.2.5 (fuzzyc parser, Gradle build). `gradle deploy` fails on a modern system
    (Python distutils step); only `gradle jar copyToLib` plus manually copying ANTLR/commons jars gives a working
    joern-parse. Dockerfile: docker/joern025.Dockerfile.
F2. Joern 0.2.5 silently produces no output when given a single file (it only parses files found by walking a
    directory). Run on a whole folder, it aborts on the first crashing file (train_p01452_1.c): 5,633 of 9,408
    functions were never parsed and no error marks them. We therefore run one directory per function (scripts/run_joern.sh).
F3. PrimeVul v0.1 as released: train 175,797 (4,862 vulnerable), valid 23,948 (593), test 24,788 (549);
    paired files hold 4,704 pairs, 4,685 of which have opposite labels and the same commit. The paper reports
    6,968 vulnerable / 228,800 benign / 5,480 pairs; v0.1 is smaller by design.

## Model view (from ReVeal create_ggnn_data.py and Devign data_loader/model.py)
F4. full_graph keeps only statement-level (CFG) nodes; expression nodes are dropped. Node feature = one-hot of 69
    node types + mean of word2vec vectors over nltk tokens of the statement (169 values). 12 edge types, directed,
    duplicates kept; no reverse edges. Nodes with no kept edge are removed. Functions with no output, 0 or >=500
    kept nodes, or no edges are dropped without a count.
F5. Mean of word vectors is order-free: token reorderings within a statement are invisible; out-of-vocabulary
    tokens become zero vectors but still count in the mean.
F6. Devign's readout (1-D convolution over node sequence) depends on node order, which comes from iterating a
    Python set of string keys (hash-seed dependent). ReVeal's GGNNSum readout is a sum and is order-free.
    Experiment pending.
F7. ReVeal's type_map lacks ThrowStatement and CFGExceptionNode; create_ggnn_data.py would raise KeyError on such
    functions.

## RQ1: coverage on PrimeVul pairs (9,408 functions)
F8. Usable under ReVeal's rules: 8,443 (89.7%). Joern skipped the function: 555 (only 73 printed a parse error);
    too large (>=500 statements): 330; unknown node type: 72; timeout: 5; crash: 3. Vulnerable 89.9% vs
    patched 89.6% usable. Pairs with both sides usable: 4,214 (89.6%).
F9. ReVeal's control / data / control+data graphs keep all nodes, so 1,831 of 4,214 pairs (43%) exceed the
    500-node limit; only 2,383 pairs remain.
F10. Silent partial parses: among usable functions, 612 (7.2%) have fewer than 75% of code lines covered by any
    Joern node, 127 (1.5%) fewer than 50%, and 68 (0.8%) have their last node before the middle of the function.

## RQ2: pair-level view equivalence (4,214 pairs, no pair has identical source)
F11. Identical model view, full graph: type-only 796 proven (18.9%; up to 19.8% with 38 undecided);
     type+token bag (any word2vec) 76 (1.8%); type+token sequence 66 (1.6%).
     Pairwise-correct ceiling for ReVeal/Devign as published: 98.2%. data edges + bag: 159/2,382 (6.7%).
     This contradicts ReVeal's claim that distinct inputs always give distinct feature vectors.
F12. The 76 invisible fixes: header/initializer list 18, preprocessor 12, comments 2, braces 1, token order
     within a statement 10, real body changes 33 (manual reading, results/rq2_identical_full_bag.txt).
F13. In 44 of 76 the changed lines carry no Joern node at all (construction failure); in 19 all changed lines
     have nodes but the view discards them (information-preservation failure); 4 mixed; 9 change no code line.
     In 19 of 76, Joern's last node lies before the middle of the function.
F14. Some invisible changes are real fixes (bounds check moved before access in && chains: #3, #5, #43, #64;
     argument order #11, #32; blockLocalFileAccess false->true #53; host check in #else #1). Others are not
     security changes in this function (comment, braces, rename): PrimeVul label noise.
F15. PrimeVul data defect: in #12, #15, #30, #33 the "patched" function contains both the old and the new
     signature line.

## Pending
- Feature-level equality with a trained word2vec (OOV effect).
- Devign node-order experiment (F6).
- Coverage on the full PrimeVul splits (label bias between vulnerable and benign functions).
- VulnPatchPairs; invariance under Risse and Böhme's 11 transformations; RQ3 training.

## RQ2 at feature level (word2vec)
F16. ReVeal trains word2vec on whitespace-split code (word2vec_train.py, min_count=1, 100 dims) but builds
     node features from nltk tokens (create_ggnn_data.py). On the 4,214 PrimeVul pairs, 10.6% of statement tokens
     have no vector with a train-only vocabulary (9.9% with ReVeal's default of training on train+test), and 1.7%
     of statements have no token with a vector, so their text part is the zero vector.
F17. With these vocabularies, 121 pairs (2.9%; 2 more undecided) have identical node features and graph for the
     vulnerable and patched function (train-only vocabulary); 119 (+1) with the all-splits vocabulary.
     45 pairs more than the token-bag level (76). Pairwise-correct ceiling for ReVeal/Devign as published: 97.1%.
F18. ReVeal's word2vec script defaults to training on code_train.json and code_test.json, so the embedding sees
     test functions.

## RQ2 at feature level (word2vec)
F16. ReVeal trains word2vec on whitespace-split code (word2vec_train.py, min_count=1, 100 dims) but builds
     node features from nltk tokens (create_ggnn_data.py). On the 4,214 PrimeVul pairs, 10.6% of statement tokens
     have no vector with a train-only vocabulary (9.9% with ReVeal's default of training on train+test), and 1.7%
     of statements have no token with a vector, so their text part is the zero vector.
F17. With these vocabularies, 121 pairs (2.9%; 2 more undecided) have identical node features and graph for the
     vulnerable and patched function (train-only vocabulary); 119 (+1) with the all-splits vocabulary.
     45 pairs more than the token-bag level (76). Pairwise-correct ceiling for ReVeal/Devign as published: 97.1%.
F18. ReVeal's word2vec script defaults to training on code_train.json and code_test.json, so the embedding sees
     test functions.

## RQ1 on the full PrimeVul v0.1 (224,533 functions)
F19. Usable under ReVeal's rules: 207,337 (92.3%); 17,196 dropped. Vulnerable 89.22% usable vs benign 92.43%
     (chi2=84.8, p=3e-20). Categories (vulnerable / benign): Joern skipped 6.26/6.94%, too large 3.68/0.35%,
     unknown node type 0.78/0.28%, crash 7, timeout 2. 9 of 4,491 batches crashed and were rerun per function.
F20. The gap is explained by length. Stratified by decile of length, the Mantel-Haenszel OR for being usable was
     0.82 (p=7e-6), but the top decile spans 60-21,192 lines. With log2 length bins the OR is 1.05 (p=0.32), and
     with project x log2 length strata (754 projects, 1,506 informative strata) 1.06 (p=0.35). Joern failure
     OR 0.91 (p=0.18). Only the unknown-node-type case (C++ exceptions) differs: OR 1.66 (p=0.03).
F21. The dropped set is where vulnerabilities concentrate: functions over 510 lines are 5-16% usable, and
     vulnerable functions make up 27% of them versus 2.7% overall. Vulnerable share among dropped functions
     3.8% vs 2.6% among kept. Evaluation on ReVeal's inputs therefore covers shorter functions than the dataset.
F22. ReVeal as released cannot process PrimeVul without code changes: 661 functions contain ThrowStatement or
     CFGExceptionNode, missing from type_map, and create_ggnn_data.py raises KeyError on them.

## Training code (Devign re-implementation used by ReVeal)
F23. trainer.py selects the model on the training set: the periodic "validation" calls get_next_train_batch
     (line 159) and tracks accuracy, not F1. The final "Test Accuracy/Precision/Recall/F1" line is also computed
     on training batches (lines 184-185). utils.initialize_batch uses np.arange(0, total - 1), dropping the last
     example of every split. The ReVeal paper describes early stopping on validation F1 with patience 50; the code
     uses training accuracy with patience 100. Our runs use the original model, DataEntry and batching with a
     corrected loop (selection on validation F1, one test evaluation, no dropped examples).

## RQ3 first results: PrimeVul pairs (train 6,876 / valid 820 / test 732 functions; 5 seeds)
F24. ReVeal GGNN (GGNNSum): accuracy 49.8 +/- 0.7, F1 56.1 +/- 2.2, P-C 4.9 +/- 1.4, P-V 59.7 +/- 5.5,
     P-B 30.1 +/- 5.3, P-R 5.4 +/- 0.3. P-C equals P-R: no pair-level discrimination. Node order changes no
     prediction (max probability change 1e-5); all 12 identical-view test pairs receive identical predictions.
     The input ceiling (P-C <= 97.1%) is far above the achieved 4.9%: for this model most of the failure is in
     learning, not in the graph.
F25. Devign with the released hyperparameters (lr 1e-4, weight decay 1e-3) collapses to a constant prediction:
     seed 1 predicts every test function vulnerable (P-V 1.0, F1 0.667, loss ln 2). Node order moves its output
     (max change 1.3e-3, about 100x GGNN's numerical noise) but no prediction flips. To be completed after
     all seeds, plus a non-collapsed setting for the node-order test.

## VulnPatchPairs (Risse and Bohme 2024; released files)
F26. 11,743 pairs (23,486 functions) in the released train/valid/test files, against 13.1k reported in the paper.
     256 pairs (2.2%) have identical vulnerable and patched text, so the pairwise ceiling is 97.8% before any graph.
F27. Coverage under ReVeal's rules: 98.1% vulnerable / 98.0% patched usable (p=0.64); 11,500 pairs with both sides
     usable. Higher than PrimeVul (89.7%): FFmpeg and QEMU are the projects Devign was built on.
F28. Identical model view (full graph): type-only 3,689 (32.1%, up to 32.6%), token bag 536 (4.7%), token sequence
     517 (4.5%); 280 of the 536 beyond the 256 textual duplicates. data edges + bag 9.5%. P-C ceiling 95.3%.
F29. Devign, released settings, 5 seeds: accuracy 50.2 +/- 0.3, F1 66.1 +/- 0.9, P-C 0.9 +/- 1.4, P-V 96.5 +/- 5.6.
     Seeds 1, 2, 5 predict every function vulnerable. In the two seeds that are not fully collapsed, changing only
     the node order (PYTHONHASHSEED 0-9, identical graph and features) flips 107/732 (14.6%, seed 3) and 43/732
     (5.9%, seed 4) test predictions; P-C ranges 1.6-3.6% (seed 3) and 0.8-1.9% (seed 4) across the 10 orders.
     GGNNSum: 0 flips in all seeds. Devign therefore violates condition (c) of Proposition 1 (equivalent views,
     different outputs), and its results depend on an unreported hash seed.
F30. Devign with lr 1e-3 and no weight decay also collapses on PrimeVul pairs: accuracy 49.9 +/- 0.2,
     P-V 99.3 +/- 0.4, P-C 0.1 +/- 0.1. Node-order flips 0, 5, 12, 6, 8 of 732 (4 of 5 seeds). Across all ten
     Devign runs, 6 change predictions under node order alone; GGNNSum changes none. Pair-level training gives
     Devign too little signal; a non-collapsed Devign needs function-level training (RQ3).

## Invariance: Risse and Bohme's transformations (VulnPatchPairs version of transformations.py), 2,298 usable test functions
F31. ReVeal's view is unchanged (token bag and sequence) under appending a comment (tf05), inserting whitespace
     (tf07), and appending a benign or vulnerable training function as a comment (tf10, tf13): 100%. Risse and
     Bohme report comment insertion of training code among the most damaging changes for transformer models;
     the graph view is immune by construction. tf09 (remove comments) is a no-op on all 2,298 functions:
     VulnPatchPairs contains no comments.
F32. Dead-code transformations always change the view: append dead function tf04 (2.3% identical, 3.0% dropped
     as too large), move body into helper tf06 (8.0%), insert call plus helper tf08 (0%, 0.6% dropped). ReVeal's
     inputGeneration keeps every function in the file, so an appended unused function becomes part of the graph.
F33. Three transformations are not semantics-preserving as implemented: tf02 ("reorder parameters") rebuilds the
     function as head + parameters + code.split(")")[1], deleting the body after the next ')': median transformed
     length 18% of the original; 1,364 of 1,511 changed functions lose more than half their text. tf01 ("rename
     parameters") renames `void` in `f(void)` everywhere, including the return type, giving invalid C
     (5.1% become unparseable). tf03 ("rename function") uses str.replace, renaming other identifiers that
     contain the name (net_init_tap_one -> qo_one).
F34. tf12 (remove newlines and tabs) changes 12.2% of views; joining lines breaks preprocessor directives.
F35. The code-deleting line in tf_2 (code.split(")")[1]) is present in all three released versions of
     transformations.py (CodeXGLUE, VulDeePecker, VulnPatchPairs); the CodeXGLUE and VulnPatchPairs versions differ
     only in one tf_11 argument. tf_1 and tf_3 are identical across versions. The released code for their
     "reorder parameters" transformation therefore removes most of the function body in their main experiments too
     (to be quantified on CodeXGLUE test).
F36. On the CodeXGLUE defect-detection test set (2,732 functions, the split Risse and Bohme use), the released
     tf_2 changes 1,793 functions; median transformed length is 18% of the original, and 1,587 functions (58.1% of
     the test set) lose more than half of their text (scripts/check_tf2_codexglue.py). Their reported sensitivity
     to "reordering parameters" is therefore measured largely on functions with most of their body removed.
     Report factually; let the supervisor decide whether to notify the authors before submission.

## RQ3: does structure help? (results/rq3_runs.jsonl, rq3_baselines.jsonl; 3 seeds each)
37. **Test PR-AUC (%), chronological split:** GGNN full 9.0±0.3, none 10.1±0.4, AST 10.1±0.4, CDG 9.1±0.8, DDG 8.5±0.9, dominance 9.8±0.4, flows 9.1±0.9; Devign full 10.4±0.6, none 11.9±0.2; code metrics 11.9. ROC-AUC: GGNN full 76.7, none 79.9; Devign full 86.5, none 88.6; metrics 83.4.
38. **Removing edges never hurts.** GGNN PR-AUC full vs none: chronological 9.0 vs 10.1, random 10.5 vs 12.7, cross-project 6.5 vs 8.9; Devign 10.4 vs 11.9. No single edge set beats no edges. Code metrics match or beat every GNN on every split (11.9 / 13.4 / 10.3).
39. **The view keeps only four edge groups.** On the test split (22,628 functions) AST edges between statement nodes are absent in 100% of functions, so the AST-only model equals the no-edge model (identical metrics). Mean edges per function: full 161.4 = flows 34.7 + CDG 33.0 + DDG 32.9 + dominance 60.7 (sum 161.3); the remaining seven edge types contribute about 0.1. DDG is empty for 8.9% of functions and CDG for 0.3%; these get self-loops (train_rq3.py line 49).
40. **Pair-level separation stays near zero.** P-C on PrimeVul paired test functions: GGNN full 3.1±1.5, none 0.4±0.4; Devign full 1.6±0.5, none 3.3±3.1; metrics 2.5. Consistent with the RQ2 ceilings.
41. **UniXcoder baseline (chronological split, 1 seed, 2 epochs, 512 tokens, same training sample):** test PR-AUC 9.8, F1 14.2, ROC-AUC 83.6, VD-S 95.2; P-C 0.5% (435 pairs; P-V 63.4, P-B 32.6, P-R 3.4). Below code metrics (11.9) and Devign without edges (11.9), at the level of GGNN without edges (10.1). Training on a 6 GB GPU: about 4.4 h per epoch.

## ReVeal phase II (representation learning; Vuld_SySe/representation_learning)
42. **ReVeal's phase-II evaluation pools all splits.** api_test.py loads the train, valid and test graph features, concatenates them and draws 30 random 80/20 splits; phase-II test functions therefore include functions from the part on which the GGNN that produced the features was trained. Our phase-II run trains only on the training sample and tests on the official chronological test split.
43. **ReVeal's phase-II prediction code fails or drops data.** trainer.predict_proba extends a list with per-row tensors and calls np.array on it, which raises ValueError for more than one row with our package versions; its test iterator returns one prediction fewer than the inputs (199 for 200 in our check). We use ReVeal's trained MetricLearningModel, SMOTE balancing and defaults unchanged, and apply the model directly to every input (scripts/reveal_phase2.py).
44. **UniXcoder, 3 seeds (chronological split):** PR-AUC 9.6±0.3, F1 13.8±0.4, ROC-AUC 83.5±0.1, VD-S 95.0±0.6, P-C 1.0±0.6. Below code metrics (11.9).
45. **ReVeal phase II lowers performance.** On embeddings of the rerun GGNN models (same seeds), ReVeal's representation learning (SMOTE + triplet loss, its defaults) gives PR-AUC 7.2±0.4 for both full and no-edge embeddings (GGNN alone: 8.6±0.7 and 10.1±0.4); F1 11.3 / 11.5, ROC-AUC 73.9 / 75.9, P-C 2.6 / 1.7.
46. **GGNN with edges is not bit-reproducible on GPU.** Rerunning with the same seeds reproduces the no-edge model exactly (difference 0.00) but changes the full-edge model by up to 1.05 PR-AUC points (8.6±0.7 rerun vs 9.0±0.3 original), consistent with non-deterministic GPU scatter operations in message passing.

## Review additions
47. **Dataset-wide equivalent views (feature level, 207,337 usable PrimeVul functions):** 7,595 classes with >1 function covering 21,967 functions (10.6%), 0 undecided; 227 mixed-label classes covering 1,809 functions, 238 unavoidable errors; dataset-level accuracy ceiling 99.89%; 246 of 5,357 vulnerable functions (4.6%) share their view with a benign function.
48. **View-level leakage across the official split:** 1,444 of 22,628 test functions (6.4%) have a view that occurs in training (1,351 same label, 93 conflicting); 10 of them vulnerable.
49. **Paired bootstrap (2,000 resamples per seed, mean of 3 seeds), PR-AUC no edges minus with edges:** GGNN chrono all +1.65 [0.83, 2.45], flows +1.05 [0.26, 1.84], CDG +1.06 [0.28, 1.85], DDG +1.67 [0.77, 2.58], dominance +0.38 [-0.39, 1.19]; random +2.34 [1.49, 3.21]; cross-project +2.47 [1.64, 3.32]; Devign chrono +1.43 [0.96, 1.93]. Chrono GGNN full/none predictions come from the reruns (rq3_runs_saved). Test positives 460/22,628; P-C on 366 pairs (graph models) and 435 (text models).
50. **Coverage by length (log2 bands):** usable share vulnerable / benign 89-96% up to 511 lines; 512-1,023: 56.2 / 54.9%; 1,024-2,047: 10.0 / 6.2%; >=2,048: 3.4 / 2.6%. Vulnerable share 26-28% in the three longest bands.
51. **View-level leakage does not change RQ3:** removing the 1,444 test functions whose view occurs in training (10 vulnerable) changes PR-AUC by at most 0.22 points and ROC-AUC by at most 1.0 for every model; the order of models is unchanged.
