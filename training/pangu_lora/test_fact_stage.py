"""Regression tests for data leakage, fact loss and protocol/semantics separation."""
import copy
import importlib
import unittest


class FactStageTests(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('training.pangu_lora.fact_stage_data')
        except ModuleNotFoundError:
            self.fail('fact_stage_data implementation is required')

    def test_counterfactuals_share_group_despite_time_number_and_polarity(self):
        m = self.module()
        first = {'family': 'buy', 'actor': '妈妈', 'place': '超市', 'object': '苹果',
                 'time': '明天', 'number': '3', 'negation': '不'}
        other = dict(first, time='昨天', number='5', negation='')
        self.assertEqual(m.event_group(first), m.event_group(other))
        self.assertNotEqual(m.event_group(first), m.event_group(dict(first, actor='爸爸')))

    def test_fact_audit_detects_negation_scope_number_time_actor_place_loss(self):
        m = self.module()
        row = {'facts': [{'kind': k, 'surface': v} for k, v in
                        [('person', '妈妈'), ('place', '超市'), ('time', '明天'),
                         ('number', '3个'), ('negation', '不买')]]}
        good = m.fact_alerts(row, '妈妈明天去超市，不买3个苹果。')
        self.assertEqual(good, [])
        self.assertEqual({x['kind'] for x in m.fact_alerts(row, '爸爸昨天去医院买5个苹果。')},
                         {'person', 'place', 'time', 'number', 'negation'})

    def test_invalid_protocol_retains_raw_text_for_content_audit(self):
        m = self.module()
        result = m.output_metrics({'facts': [{'kind': 'person', 'surface': '妈妈'}],
                                   'reference_zh': '妈妈明天去超市。'}, '妈妈明天去超市。')
        self.assertFalse(result['protocol_valid'])
        self.assertEqual(result['raw_character_similarity'], 1.0)
        self.assertIsNone(result['structured_character_similarity'])
        self.assertEqual(result['fact_alerts'], [])

    def test_same_token_multiset_reordering_and_normalized_reference_leak_are_excluded(self):
        m = self.module()
        rows = [{'id': 'a', 'tokens': ['妈妈', '明天', '去', '学校'],
                 'reference_zh': '妈妈明天去学校。'}]
        exclusions = m.exclusion_index(rows)
        self.assertTrue(m.is_excluded(['学校', '去', '明天', '妈妈'], '随便', exclusions))
        self.assertTrue(m.is_excluded(['完全不同'], '妈妈 明天去学校！', exclusions))
        self.assertFalse(m.is_excluded(['爸爸', '去', '医院'], '爸爸去医院。', exclusions))

    def test_official_selection_rejects_less_than_100_and_keeps_exact_source_gloss(self):
        m = self.module()
        rows = [{'Number': 'test-%05d' % i, 'Translator': 'A',
                 'Chinese Sentences': '参考%d。' % i, 'Gloss': '我/咖啡/%d/。' % i}
                for i in range(101)]
        result = m.select_official(rows, excluded_ids={'test-00000'}, exclusions=m.exclusion_index([]))
        self.assertEqual(len(result), 100)
        self.assertNotIn('CE-CSL/test/test-00000', {r['id'] for r in result})
        self.assertEqual(result[0]['tokens'], next(r['Gloss'].split('/') for r in rows
                         if r['Number'] == result[0]['source_row_id']))
        self.assertFalse(result[0]['real_tfnet_prediction'])
        with self.assertRaisesRegex(ValueError, '100'):
            m.select_official(rows[:99], excluded_ids=set(), exclusions=m.exclusion_index([]))


if __name__ == '__main__':
    unittest.main()
