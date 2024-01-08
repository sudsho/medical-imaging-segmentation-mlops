"""Triton Python backend: pre-process raw CT volume into a 96^3 patch tensor."""
import json
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        self.a_min = -1000.0
        self.a_max = 400.0

    def execute(self, requests):
        responses = []
        for request in requests:
            in_t = pb_utils.get_input_tensor_by_name(request, "raw_volume")
            arr = in_t.as_numpy().astype(np.float32)
            arr = np.clip(arr, self.a_min, self.a_max)
            arr = (arr - self.a_min) / (self.a_max - self.a_min)
            out = pb_utils.Tensor("preprocessed", arr.astype(np.float32))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses

    def finalize(self):
        pass
