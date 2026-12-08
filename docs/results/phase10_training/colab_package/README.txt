CognixRoute Phase 10 Google Colab Free-Tier Training Package
=============================================================

Contents:
- CognixRoute_Phase10_Training_Colab.ipynb : Ready-to-run Google Colab notebook (Free T4 GPU or CPU, zero paid dependencies)
- train_phase10_colab.py                   : Standalone trainer using BAAI/bge-small-en-v1.5 + TF-IDF + structural features
- data/track_a_eligible_only/              : Strictly approved/validated records ONLY (3,894 core + 2,946 intent_dataset_v2; 0 quarantined/pending rows)
- data/track_b_expanded/                   : Track A + diverse zero-leakage Phase 10 expansion (marked human_approved=False pending review)
- imported_reviews_audit.json              : Exact provenance & human-review import audit (444 approved, 3,606 quarantined, 0 rejected)

Governance:
- Newly trained artifacts remain strictly experimental (`production_active=False`) until remaining human reviews and runtime E2E gates pass.
