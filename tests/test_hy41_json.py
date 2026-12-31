"""Differential JSON masks across complete pieces, byte fragments and schema rules."""
import json
import os
import random
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "server")))
from hy41_masks import JsonMasks
from json_schema_dfa import JsonSchemaDFA, VocabMasker


class Pieces:
    def __init__(self):
        chars = ' {}[],"\\\b\t\n01239.falsenutrE+-:az東💕á🙂'
        rng = random.Random(19)
        self.parts = [f'<0x{i:02X}>' for i in range(128, 256)]
        self.parts += list(dict.fromkeys(
            list(map(chr, range(128))) + list(chars) + [
                ' \t 🙂', '  tru', '  false', '  -', '  97', '  [0', '    {', '  :1}', ' }]', ' ","',
                '  ]}', ' ] ', '  ,3.5 ', '  28', '  e+2', '  ,', '  2}', '012', '234', '002', '00',
                'name":"', '"x":', 'a" : "東京', '  "\\"', '"a"', '"}\\n', '}}', '\\u1234', 'z", "y']
            + [''.join(rng.choices(chars, k=rng.randrange(2, 6))) for _ in range(200)]))

    def get_vocab(self):
        return {t: i for i, t in enumerate(self.parts)}

    def decode(self, ids, skip_special_tokens=False):
        return "�" if ids[0] < 128 else self.parts[ids[0]]


def cases():
    yield {}, '{}'
    yield {}, '[[false,true,null],[],1.23e-3, -6.4E+2, 0, {"x":"\\\\a","雪":"❤️","z":0}]'
    yield {'type':'number'}, '-1.4e+23'
    yield {'type':'array','items':{'type':'integer','multipleOf':5}}, '[15 ,55, 0, -50, 7.5e1 ]'
    yield {'type':'object','properties':{'m':{'minimum':15}}}, '{"m":15 , "x":-0.522e-23}'
    yield {'type':'object','additionalProperties':False,'properties':{'a':{},'b':{}},
           'required':['b']}, '{"a":1023 , "b":0.00 }'
    yield {'type':'number','minimum':5}, '53'
    yield {'type':'object'}, '{"a":0,"b":{"J":42},"aa":false,"anything":"q\\"r"}'
    yield {'type':'object', 'properties':{'name':{'type':'string','enum':['foo','food']},
        '🙂':{'const':'á'},'number':{'type':'integer','minimum':2}},
        'required':['name'], 'additionalProperties':False}, '{"name":"food","🙂":"á","number":21}'
    yield {'type':'object','additionalProperties':False,'patternProperties':{'^abc':{'type':'boolean'}}}, '{"abcde":true}'
    yield {'maxProperties':2, 'properties':{'notok':False}}, '{"a":2,"b":3}'
    yield {'type':'string','maxLength':5,'minLength':3}, '"ab🙂cd"'
    yield {'type':'string','maxLength':0}, '""'
    yield {'type':'string','minLength':3}, '"a\\n🙂b"'
    yield {'type':'string','maxLength':1}, '"\\ud83d\\ude42"'
    yield {'type':'string','maxLength':8}, '"é\\\\\\"\\u00e0东"'
    yield {'type':'object','additionalProperties':{'type':'boolean'}}, '{"answer":true}'
    yield {'type':'object','additionalProperties':False,'patternProperties':{'^z$':False},
           'properties':{'one':{}}}, '{"one":123}'
    yield {'type':'array','items':{'type':'string','maxLength':6}}, '["",' + '"123456","a","á汉字","a\\n\\tb"]'
    yield {'type':'string','const':'🙂'}, '"\\ud83d\\ude42"'
    yield {'type':'object','additionalProperties':False,'properties':{'🙂':{}}}, '{"\\ud83d\\ude42":true}'
    yield {'type':'array', 'items':{'enum':[True,False]}}, '[true, false]'
    yield {'anyOf':[{'type':'array'},{'type':'object'}]}, '{"a":-1}'


class JSONMasksTest(unittest.TestCase):
    def setUp(self):
        self.ref = VocabMasker(Pieces())
        self.fast = JsonMasks(self.ref)

    def compare(self, dfa, eos):
        key = dfa.cache_key()
        a = self.fast.allowed_ids(dfa, eos)
        b = self.ref.allowed_ids(dfa, eos)
        self.assertEqual(a, b, (key,set(a)^set(b)))
        self.assertEqual(key, dfa.cache_key())
        self.assertEqual(a.vocab_size, self.ref.size)

    def run_case(self, item):
        schema, text = item
        dfa = JsonSchemaDFA(schema)
        for i, byte in enumerate(text.encode()):
            self.compare(dfa, (1, 4) if i%2 else (6,))
            self.assertTrue(dfa.feed(bytes([byte])), (schema, text, i))
        self.assertTrue(dfa.is_complete())
        self.compare(dfa, (11,))
        self.compare(dfa, ())
        self.assertFalse(dfa.feed('!'))
        self.compare(dfa, (1,))

    def test_boundaries(self):
        self.ref.MAX_STATES = 23
        self.ref.MAX_CACHED_IDS = 1400
        for case in cases():
            self.run_case(case)
        self.assertLessEqual(len(self.fast.states), self.ref.MAX_STATES)
        self.assertLessEqual(self.fast.count, self.ref.MAX_CACHED_IDS)

    def test_reuse_only_with_matching_length_constraints(self):
        span = self.fast.span
        schema = {"type": "string", "minLength": 2*span, "maxLength": 6*span}
        states = {}
        for n in range(6*span + 1):
            for ch in ("a", "🙂"):
                dfa = JsonSchemaDFA(schema)
                self.assertTrue(dfa.feed('"' + ch*n))
                self.compare(dfa, (1,))
                ids = self.fast.allowed_ids(dfa, (1,))
                self.assertIs(states.setdefault(n, ids), ids)
        self.assertIs(states[0], states[span-1])
        self.assertIs(states[2*span], states[5*span])
        self.assertIsNot(states[2*span-1], states[2*span])
        self.assertIsNot(states[6*span], states[6*span-1])
        dfa = JsonSchemaDFA(schema)
        self.assertTrue(dfa.feed('"' + "a"*(6*span - 1) + "\\ud83d"))
        self.compare(dfa, (1,))
        self.assertNotEqual(self.fast.allowed_ids(dfa, (1,)), states[6*span])
        self.assertTrue(dfa.feed("\\ude42"))
        self.compare(dfa, (1,))
        self.assertIs(self.fast.allowed_ids(dfa, (1,)), states[6*span])
        self.run_case(({"minLength": 1, "maxLength": 3, "enum": ["ac", "bd"]}, '"ac"'))
        self.run_case(({"minLength": 1, "maxLength": 3, "enum": ["ac", "bd"]}, '"bd"'))

    def test_concurrent(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(self.run_case, cases()))

    def test_random_keys(self):
        rng = random.Random(1702)
        for _ in range(10):
            keys = [''.join(rng.choices('京🙂\n\\"a0123', k=rng.randrange(8))) for _ in range(4)]
            self.run_case(({'type':'object'},json.dumps(dict.fromkeys(keys,'x'),ensure_ascii=False)))


if __name__ == "__main__":
    unittest.main()
