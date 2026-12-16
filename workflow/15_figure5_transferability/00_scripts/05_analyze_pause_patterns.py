#!/usr/bin/env python3
"""Figure 5C: fixed-position motif matches and exploratory shared pattern."""

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. Paths and fixed sequence definitions
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '15_figure5_transferability')

SRC = ROOT / '02_sequence_comparison'
OUT = ROOT / '03_pattern_analysis'

EXPECTED = {
    'ecoli': {'I': 3083, 'II': 8936},
    'bsub': {'I': 1579, 'II': 2156},
}

POSITIONS = list(range(-51, 0)) + list(range(1, 51))
IDX = {p: i for i, p in enumerate(POSITIONS)}
BASES = 'ACGT'

KNOWN = {
    'ecoli': {-10: 'G', -1: 'CT', 1: 'G'},
    'bsub': {-11: 'T', -10: 'T', -8: 'T', -7: 'T', -6: 'T'},
}

NAMES = {
    'ecoli': 'G-10_Y-1_G+1',
    'bsub': 'TTNTTT',
}

REFERENCE = {
    'ecoli': 'G',
    'bsub': 'T',
}

SHARED = {
    -9: 'G',
    -8: 'G',
    -2: 'T',
    -1: 'G',
}


def match_count(seq, rule):
    return sum(
        seq[IDX[p]] in allowed
        for p, allowed in rule.items()
    )


# ============================================================
# 2. Unit tests for coordinate and motif definitions
# ============================================================

def test_rules():

    assert len(IDX) == 101 and 0 not in IDX

    assert [
        IDX[p] for p in (-11, -10, -9, -8, -7, -6, -2, -1, 1)
    ] == [
        40, 41, 42, 43, 44, 45, 49, 50, 51
    ]

    for rule in KNOWN.values():

        seq = list('A' * 101)

        for p, allowed in rule.items():
            seq[IDX[p]] = allowed[0]

        assert match_count(seq, rule) == len(rule)

        # Mutate each required nucleotide separately.
        for p, allowed in rule.items():

            changed = seq.copy()

            changed[IDX[p]] = next(
                b for b in BASES if b not in allowed
            )

            assert match_count(changed, rule) == len(rule) - 1

    # Eco: Y must accept both C and T.
    eco = list('A' * 101)
    eco[41], eco[50], eco[51] = 'G', 'T', 'G'

    assert match_count(eco, KNOWN['ecoli']) == 3

    # Bsu: N may be any nucleotide.
    bsu = list('A' * 101)
    bsu[40:46] = list('TTGTTT')

    assert match_count(bsu, KNOWN['bsub']) == 5

    # Shared pattern: test all five match counts.
    seq = list('A' * 101)

    assert match_count(seq, SHARED) == 0

    for k, (p, b) in enumerate(SHARED.items(), 1):

        seq[IDX[p]] = b

        assert match_count(seq, SHARED) == k

    print('COORDINATE AND MOTIF UNIT TESTS: PASS')


# ============================================================
# 3. Read existing Figure 5B pause sequences
# ============================================================

def read_sites():

    data = pd.read_csv(
        SRC / 'figure5b_sequence_sets.tsv.gz',
        sep='\t',
        dtype={'pair_id': str},
    )

    d = data.loc[data['label'].eq(1)].copy()

    assert d['sample_type'].eq('pause').all()

    assert d['pause_group'].eq(
        d['sample_transfer_group']
    ).all()

    assert set(d['target_species']) == set(EXPECTED)

    assert not d[[
        'target_species',
        'pair_id',
        'pause_group',
        'sequence_101bp',
    ]].isna().any().any()

    assert not d.duplicated([
        'target_species', 'pair_id'
    ]).any()

    assert d['sequence_101bp'].str.fullmatch(
        '[ACGT]{101}'
    ).all()

    assert len(d) == sum(
        sum(g.values()) for g in EXPECTED.values()
    )

    assert set(d['pause_group']) == {'I', 'II'}

    for sp, groups in EXPECTED.items():

        for group, n in groups.items():

            sub = d.loc[
                d['target_species'].eq(sp)
                & d['pause_group'].eq(group)
            ]

            assert len(sub) == n

    print('INPUT SITE QC: PASS', len(d))

    return d


# ============================================================
# 4. Verify consistency with Figure 5B nucleotide counts
# ============================================================

def check_frequencies(d):

    f = pd.read_csv(
        SRC / 'figure5b_nucleotide_frequencies.tsv',
        sep='\t',
    )

    f = f.loc[f['sample_type'].eq('pause')]

    assert len(f) == 2 * 2 * 101 * 4

    assert not f.duplicated([
        'target_species',
        'pause_group',
        'position',
        'nucleotide',
    ]).any()

    for (sp, g), sub in d.groupby([
        'target_species', 'pause_group'
    ]):

        m = np.frombuffer(
            ''.join(sub['sequence_101bp']).encode('ascii'),
            dtype=np.uint8,
        ).reshape(len(sub), 101)

        counts = np.stack([
            (m == ord(b)).sum(axis=0)
            for b in BASES
        ])

        ref = f.loc[
            f['target_species'].eq(sp)
            & f['pause_group'].eq(g)
        ]

        assert len(ref) == 404

        assert ref['n_sequences'].eq(len(sub)).all()

        old = ref.pivot(
            index='nucleotide',
            columns='position',
            values='nucleotide_count',
        ).reindex(
            index=list(BASES),
            columns=POSITIONS,
        )

        assert np.array_equal(
            counts, old.to_numpy()
        ), (sp, g)

    print('FIGURE 5B FREQUENCY REPLAY: PASS')


# ============================================================
# 5. Annotate known motifs and shared patterns
# ============================================================

def annotate(d):

    rows = []

    for r in d.itertuples(index=False):

        sp = r.target_species
        s = r.sequence_101bp

        rule = KNOWN[sp]

        known = int(
            match_count(s, rule) == len(rule)
        )

        flags = {
            f'match_{p}_{b}': int(s[IDX[p]] == b)
            for p, b in SHARED.items()
        }

        score = sum(flags.values())

        # Complete shared pattern conflicts with
        # the corresponding complete known motif.
        assert not (known and score == 4)

        rows.append(dict(
            target_species=sp,
            pair_id=r.pair_id,
            pause_group=r.pause_group,
            known_motif=NAMES[sp],
            known_motif_present=known,
            plus1_base=s[IDX[1]],
            plus1_reference_present=int(
                s[IDX[1]] == REFERENCE[sp]
            ),
            **flags,
            shared_match_count=score,
        ))

    return pd.DataFrame(rows)


# ============================================================
# 6. Calculate conditional cross-species detection rates
# ============================================================

def summarize(sites):

    rows = []

    def add(sp, analysis, feature, stratum, category, sub):

        ni = int(sub['pause_group'].eq('I').sum())
        nii = int(sub['pause_group'].eq('II').sum())

        n = ni + nii

        assert n == len(sub)

        rows.append(dict(
            target_species=sp,
            analysis=analysis,
            feature=feature,
            stratum=stratum,
            category=category,
            n_group_I=ni,
            n_group_II=nii,
            n_total=n,
            detection_pct=100 * ni / n if n else np.nan,
            miss_pct=100 * nii / n if n else np.nan,
        ))

    for sp in EXPECTED:

        d = sites.loc[
            sites['target_species'].eq(sp)
        ]

        # Direction 1:
        # Known motifs and +1 reference nucleotide.
        for feature, column in [
            (NAMES[sp], 'known_motif_present'),
            ('+1' + REFERENCE[sp], 'plus1_reference_present'),
        ]:

            for k, name in [(0, 'absent'), (1, 'present')]:

                add(
                    sp,
                    'known_feature',
                    feature,
                    'all',
                    name,
                    d.loc[d[column].eq(k)],
                )

        # Direction 2:
        # Shared pattern across all sites and sites
        # without the complete known motif.
        for stratum, sub in [
            ('all', d),
            (
                'known_motif_absent',
                d.loc[d['known_motif_present'].eq(0)],
            ),
        ]:

            for k in range(5):

                add(
                    sp,
                    'shared_pattern',
                    'GGNNNNNTG',
                    stratum,
                    str(k),
                    sub.loc[sub['shared_match_count'].eq(k)],
                )

    result = pd.DataFrame(rows)

    assert len(result) == 28

    valid = result.loc[result.n_total.gt(0)]

    assert np.allclose(
        valid['detection_pct'] + valid['miss_pct'],
        100,
    )

    # Verify that every partition recovers
    # the corresponding original sample counts.
    for (sp, analysis, feature, stratum), sub in result.groupby([
        'target_species',
        'analysis',
        'feature',
        'stratum',
    ]):

        d = sites.loc[
            sites['target_species'].eq(sp)
        ]

        if stratum == 'known_motif_absent':

            d = d.loc[
                d['known_motif_present'].eq(0)
            ]

        assert sub['n_group_I'].sum() == (
            d['pause_group'].eq('I').sum()
        )

        assert sub['n_group_II'].sum() == (
            d['pause_group'].eq('II').sum()
        )

    print('SUMMARY AND PARTITION QC: PASS')

    return result


# ============================================================
# 7. Run analysis and save results only after QC
# ============================================================

def main():

    test_rules()

    d = read_sites()

    check_frequencies(d)

    sites = annotate(d)

    summary = summarize(sites)

    assert len(sites) == len(d)

    assert not sites.duplicated([
        'target_species', 'pair_id'
    ]).any()

    OUT.mkdir(exist_ok=True)

    sites.to_csv(
        OUT / 'figure5c_site_patterns.tsv.gz',
        sep='\t',
        index=False,
        compression='gzip',
    )

    summary.to_csv(
        OUT / 'figure5c_pattern_summary.tsv',
        sep='\t',
        index=False,
        float_format='%.6f',
        na_rep='NA',
    )

    print(
        summary.round(3).to_string(
            index=False,
            na_rep='NA',
        )
    )

    print('FIGURE 5C PATTERN ANALYSIS: PASS')
    print('Site records:', len(sites))
    print('Summary records:', len(summary))
    print('Output:', OUT)


if __name__ == '__main__':
    main()
