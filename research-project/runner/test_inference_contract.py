"""Guard the operational period partition against frozen inference math drift."""
import ast,unittest
from pathlib import Path


def loop(path):
    tree=ast.parse(path.read_text())
    return next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='period')


def scientific_statements(node):
    result=[]
    for statement in node.body:
        keep=isinstance(statement,ast.With)
        if isinstance(statement,ast.Assign):
            keep=any(isinstance(t,ast.Name) and t.id in ['g','items','results','z','p','meta','predictions'] or
                     isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='predictions' for t in statement.targets)
        if isinstance(statement,ast.For) and isinstance(statement.target,ast.Name) and statement.target.id=='k':keep=True
        if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call) and isinstance(statement.value.func,ast.Attribute) and statement.value.func.attr=='to_csv':keep=True
        if keep:result.append(ast.dump(statement,include_attributes=False))
    return result


class FrozenInferenceContract(unittest.TestCase):
    def test_operational_period_partition_preserves_frozen_encoding_logits_and_probabilities(self):
        frozen=Path('/mnt/cfpb-research/analysis/repository/research-project/src/neural/infer.py')
        adapter=Path(__file__).parent/'gpu_inference.py'
        expected=scientific_statements(loop(frozen));actual=scientific_statements(loop(adapter))
        self.assertGreaterEqual(len(expected),12)
        self.assertEqual(actual,expected)


if __name__=='__main__':unittest.main()
