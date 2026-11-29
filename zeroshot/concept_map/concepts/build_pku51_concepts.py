"""MSK-CB concept annotations for PKU-MMD I (51 classes), built from the NTU-120 annotations.

Same mapping as Flora/kg_pku51.py (PRIZM's PKU KG): every PKU class takes the concepts of the NTU-120 class
of the same action; class_id = line of the class in Flora/semantics/pku51_llm.txt (1..51), because
MultiAxisConceptBank reads row class_id - 1.

Only exception: "put something inside pocket" and "take out something from pocket" both map to NTU 25
(reach into pocket), which would give two identical concept vectors. Both keep NTU 25's concepts and add
zone.front_workspace + inter.single_object_hold (the object is held in front of the body); the direction is
told apart by inter.object_release_launch (put: the object is released into the pocket) versus
dyn.lift_raise_up (take out: the object is brought up to the front). Written by Claude Opus 5.5 on 2026-11-29
from the class names and concept_bank_v1.json only, without skeleton data or experiment results, following
the pocket rule of kg_pku51.py.

Run: python concepts/build_pku51_concepts.py   -> concepts/pku51_concept_annotations.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLORA = os.path.normpath(os.path.join(HERE, '..', '..', 'Flora'))
SRC_ANN = os.path.join(HERE, 'ntu120_concept_annotations.json')
BANK = os.path.join(HERE, 'concept_bank_v1.json')
DST_ANN = os.path.join(HERE, 'pku51_concept_annotations.json')

sys.path.insert(0, FLORA)
from kg_pku51 import PKU_TO_NTU  # noqa: E402

POCKET_EXTRA = {
    'put something inside pocket': ['zone.front_workspace', 'inter.single_object_hold', 'inter.object_release_launch'],
    'take out something from pocket': ['zone.front_workspace', 'inter.single_object_hold', 'dyn.lift_raise_up'],
}


def build():
    ntu = {r['class_id']: r for r in json.load(open(SRC_ANN, encoding='utf-8'))}
    bank_ids = {c['id'] for c in json.load(open(BANK, encoding='utf-8'))}
    llm = [l.strip() for l in open(os.path.join(FLORA, 'semantics', 'pku51_llm.txt'), encoding='utf-8')]
    assert len(llm) == len(PKU_TO_NTU) == 51, (len(llm), len(PKU_TO_NTU))

    out = []
    for i, ((name, ntu_id), line) in enumerate(zip(PKU_TO_NTU, llm), start=1):
        assert line.split('"')[1].lower() == name, f'class order differs from pku51_llm.txt: {name!r}'
        concepts = list(ntu[ntu_id]['concepts'])
        concepts += [c for c in POCKET_EXTRA.get(name, []) if c not in concepts]
        unknown = [c for c in concepts if c not in bank_ids]
        assert not unknown, f'{name}: unknown concepts {unknown}'
        out.append(dict(class_id=i, class_name=name, ntu_id=ntu_id, concepts=concepts))

    with open(DST_ANN, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    key = lambda r: tuple(sorted(r['concepts']))
    same = [(a['class_name'], b['class_name']) for i, a in enumerate(out) for b in out[i + 1:] if key(a) == key(b)]
    print(f'[pku51 concepts] {len(out)} classes -> {os.path.relpath(DST_ANN, HERE)}; identical concept vectors: {len(same)}')
    for a, b in same:
        print(f'  {a}  ==  {b}')
    return DST_ANN


if __name__ == '__main__':
    build()
