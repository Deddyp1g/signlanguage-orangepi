import json
from pathlib import Path
import re
import unittest


class TfnetAscendOperatorSpecTests(unittest.TestCase):
    def test_spectral_frontend_op_is_static_and_uses_folded_weights(self):
        path = Path(__file__).parents[1] / "scripts" / "tfnet_spectral_conv_opinfo.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(spec), 1)
        op = spec[0]
        self.assertEqual(op["op"], "TFNetSpectralConv")
        self.assertEqual(op["language"], "cpp")
        self.assertEqual(op["input_desc"][0]["name"], "features")
        self.assertEqual(op["input_desc"][0]["type"], ["float16"])
        names = [item["name"] for item in op["input_desc"]]
        self.assertEqual(names, [
            "features", "conv1_weight", "conv1_bias",
            "conv2_weight", "conv2_bias",
        ])
        self.assertEqual(op["output_desc"][0]["name"], "output")
        self.assertEqual(op["input_desc"][0]["format"], ["ND"])

    def test_generated_host_contract_has_fixed_temporal_output_shape(self):
        root = Path(__file__).parents[1] / "ascend_ops" / "tfnet_spectral_conv_gen"
        host = (root / "op_host" / "tf_net_spectral_conv.cpp").read_text(encoding="utf-8")

        self.assertIn("SetDimNum(3)", host)
        self.assertRegex(host, re.compile(r"SetDim\(0,\s*1\)"))
        self.assertRegex(host, re.compile(r"SetDim\(1,\s*1024\)"))
        self.assertRegex(host, re.compile(r"SetDim\(2,\s*13\)"))
        self.assertNotIn("*y_shape = *x1_shape", host)


if __name__ == "__main__":
    unittest.main()
