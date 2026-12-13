#!/usr/bin/env python3
"""Check the new concurrent groups statically or against an overlap-enabled sdump CSV.

Treat each allocation as a whole (including nonzero offsets). Immutable pack
bindings may alias. Include mm2 split scratch even for single-split shapes.
The sdump check covers the new sites, leaving existing no-barrier groups alone.
"""
import csv
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
step = (root / 'engine/step.inc').read_text()
model = (root / 'engine/model.mm').read_text()


def bound(source, marker, writes):
    body = source.split(marker, 1)[1].split('[e dispatch', 1)[0]
    buffers = re.findall(r'setBuffer:(\S+) offset:', body)
    if not buffers or max(writes) >= len(buffers):
        raise ValueError(marker)
    return set(buffers), {buffers[i] for i in writes}


def mm(tag, output, extra=''):
    call = re.search(r'mm\(rc, "' + re.escape(tag) + r'", (\w+(?:\.\w+)?), (\w+), '
                     + output + r', M, 0, 0, 0, nil, 0, 1.0f,', step)
    if not call:
        raise ValueError(tag)
    weight, x = call.groups()
    writes = {output, 'part', 'counters'}
    return writes | {x, weight + '.w', weight + '.s'} | set(extra.split()), writes


def conflict(a, b):
    return (a[0] & b[1]) | (a[1] & b[0])


# Decode hc_pre uses hnf, no quantization, and zero ride-along bytes at PLE.
hc = model.split('bool Model::encode_hc_pre(', 1)[1]
hc = hc.replace('(o ? o : h)', 'moe_o').replace('(fuse_q8 ? x_i8 : hnf)', 'hnf')
hc = hc.replace('(inject >= 3 ? assign_pos : slot_of)', 'slot_of')
ops = {
    'hc_pre': bound(hc, 'rc.op("hc_pre")', [0, 4, 5]),
    'ple.tap': bound(step, 'rc.op("df2.tap")', [1]),
    'df2.tap': bound(step.split('if (!l.ple && df2_tap', 1)[1], 'rc.op("df2.tap")', [1]),
    'mm.ple.kv': mm('mm.ple.kv', 'yin'),
    'mm.in': mm('mm.in', 'yin'),
    'gdn.in': mm('mm.in', 'gi'),
    'attn_blocks': bound(step, 'rc.op("attn_blocks")', [2]),
    'attn_rows': bound(step, 'rc.op("attn_rows",', [6]),
    'lm.gather': bound(step, 'rc.op("lm.gather")', [1]),
    'mm.lm.head': mm('mm.lm.head', 'logits', 'lp_ctl'),
}
pairs = [('hc_pre', 'mm.ple.kv'), ('ple.tap', 'mm.ple.kv'),
         ('df2.tap', 'mm.in'), ('df2.tap', 'gdn.in'),
         ('attn_blocks', 'attn_rows'), ('lm.gather', 'mm.lm.head')]


def check(group):
    for i, name in enumerate(group):
        for prev in group[:i]:
            hazard = conflict(ops[prev], ops[name])
            if hazard:
                raise ValueError(f'{prev} vs {name} on {hazard}')


def dump(path):
    with open(path) as f:
        rows = csv.DictReader(line for line in f if not line.startswith('#'))
        group = []
        saved = 0
        for row in rows:
            name = row['op']
            if '1' in (row['barrier'], row['forced']):
                group = []
            elif name in ('mm.in', 'mm.ple.kv', 'attn_rows', 'mm.lm.head'):
                if name == 'mm.ple.kv' and group == ['df2.tap']:
                    group = ['ple.tap']
                if len(group) != 1 or (group[0], name) not in pairs:
                    raise ValueError(f'unexpected overlap {group} -> {name}')
                check(group + [name])
                saved += 1
            group.append(name)
    print(path, saved, 'omitted barriers')


if __name__ == '__main__':
    # Check the scheduling predicates as well as the bindings. In particular,
    # sparse selection writes sel/nsel and must never share the rows stage.
    for guard in ('!(overlap && (landed || df2_tap >= 0))',
                  '!(overlap && !l.ple && df2_tap >= 0)',
                  '!(overlap && completes && !sparse)',
                  'if (early) fallback(false);'):
        if guard not in step:
            raise ValueError(f'review changed overlap predicate {guard}')
    scatter = (root / 'engine/kernels/ops.metal').read_text().split('kernel void lp_scatter(', 1)[1]
    if 'if (ctl[1] != 0u || f >= ctl[0]) return;' not in scatter.split('lg[', 1)[0]:
        raise ValueError('scatter must preserve fallback logits on overflow')
    for pair in pairs:
        check(pair)
    # Negative controls for all three hazard directions.
    for a, b in [('hc_pre', 'ple.tap'), ('ple.tap', 'hc_pre'), ('mm.in', 'mm.ple.kv')]:
        if not conflict(ops[a], ops[b]):
            raise ValueError(f'missed hazard {a} -> {b}')
    print('Checked', len(pairs), 'overlap variants and RAW/WAR/WAW controls')
    for path in sys.argv[1:]:
        dump(path)
