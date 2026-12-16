import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from native_intelligence import remaining_tools


class TurnPolicy(unittest.TestCase):
    def setUp(self):
        self.tools = [dict(type='function', function=dict(name=name)) for name in
                      ('read', 'edit', 'dankattn_solve', 'dankattn_verify', 'dankattn_plan')]
        self.messages = [dict(role='user', content='A')]
        self.body = dict(native='auto', tools=self.tools, messages=self.messages)
        self.p = dict(tool_choice_mode='auto')

    def use(self, i):
        self.messages.extend([dict(role='assistant', tool_calls=[self.tools[i]]),
                              dict(role='tool', content='result')])

    def test_only_spent_tools_removed(self):
        self.use(2)
        self.use(0)
        self.assertEqual(remaining_tools(self.body, self.p)['tools'], self.tools[:2]+self.tools[3:])
        self.use(3)
        self.assertEqual(remaining_tools(self.body, self.p)['tools'], self.tools[:2])
        self.assertEqual(len(self.body['tools']), 5)
        self.messages.append(dict(role='user', content='B'))
        self.assertIs(remaining_tools(self.body,self.p), self.body)

    def test_explicit_and_unrelated(self):
        self.use(2)
        for choice in ('required', 'function', 'none'):
            self.assertIs(remaining_tools(self.body,dict(tool_choice_mode=choice)), self.body)
        del self.body['native']
        self.assertIs(remaining_tools(self.body,self.p), self.body)

    def test_optional_edit_after_handoff(self):
        self.tools[1]['function']['parameters'] = dict(type='object', properties={'path':{'type':'string'}}, required=['path'])
        self.use(2)
        tools=remaining_tools(self.body,self.p)['tools']
        self.assertTrue(tools[1]['function']['strict'])
        self.assertNotIn('strict',self.tools[1]['function'])

    def test_bulk_edit_returns_control_to_workspace(self):
        self.tools[2]['function']['name'] = 'dankattn_transform'
        self.use(2)
        self.use(1)
        self.assertEqual(remaining_tools(self.body, self.p)['tools'], self.tools[:2])
