"""Dataset-build chain for TriZOD.

The dataset-construction steps and their helpers as importable,
work-dir-parameterized modules (the steps run as ``trizod dataset <step>``;
``docs/dataset/dataset-construction.md`` describes the chain):

    scored        -- the SCORED_BY.json stamp of the scored tiers (which code
                     and snapshot scored them)
    composition   -- bound-complex detection, copy counts, declared partners
    curated       -- the reader of the hand-curated tables
    excluded      -- the chains kept out of training by hand (excluded_chains.tsv)
    withdrawn     -- the withdrawn/unlisted BMRB entries build drops
    build         -- build_final_dataset (bound removal, exclusion table,
                     dedup, ranking)
    testset       -- resolve the pinned TriZOD test set
    redundancy    -- run_mmseqs_pipeline (two-stage leakage removal + clustering)
    mmseqs        -- shared mmseqs option block, run() wrapper, leakage criterion
    representatives-- cluster_best_repr (quality-best representative override)
    package_release-- package bundle + leakage gate (input of the Parquet)
    finalize      -- assemble the deposit: Parquets, docs, provenance zip,
                     SHA256SUMS
    known_issues  -- the per-chain known issues of a release
    residual_similarity -- test components and test/training similarity below
                     the leakage rule
    shared_constructs -- test chains sharing a construct with training once
                     expression tags are removed
    construct_span -- labelled residues outside the SIFTS UniProt span
    chezod_overlap -- per-chain overlap with the CheZOD sets
    designed      -- the hand-curated designed-protein list
    croissant     -- croissant.json of the deposit
    testset_crosswalk -- every earlier TriZOD test set against the release
    release_info  -- version, licences, test-set name, G cuts, provenance blocks
    class_balance -- per-split label distribution (zones, k < 10, pi)
    uniprot_search -- MMseqs2 search for UniProt candidates of unmapped chains,
                     and the build's UniProtMapping
    export_jsonl  -- UdonPred v2 JSONL view of the release Parquet
    deploy_fasta  -- UdonPred-handoff FASTA builder
    tiers         -- release tiers, training representatives, label-source rule
    ids           -- chain-ID sort order and connected components
    paths         -- resolve_paths(): the repo-root / work-dir path contract
"""
