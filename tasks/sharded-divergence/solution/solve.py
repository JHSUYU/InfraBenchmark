"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/ondemand_optimizer.py",
 "function": "__push_to_grad_queue",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 3,
   "step": 6,
   "tensor": "blocks.4.fc1.weight",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 7,
   "tensor": "blocks.0.fc1.weight",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 1,
   "tensor": "blocks.2.fc2.weight",
   "value": "wrong"
  },
  {
   "rank": 2,
   "step": 7,
   "tensor": "blocks.1.fc1.weight",
   "value": "wrong"
  },
  {
   "rank": 0,
   "step": 3,
   "tensor": "blocks.3.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 2,
   "tensor": "blocks.2.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "rank": 0,
   "step": 4,
   "tensor": "blocks.0.fc1.weight",
   "value": "wrong"
  }
 ],
 "applied": [
  {
   "step": 3,
   "tensor": "blocks.5.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "step": 6,
   "tensor": "blocks.2.fc1.weight",
   "value": "wrong"
  },
  {
   "step": 5,
   "tensor": "blocks.0.fc1.weight",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.1.fc2.weight",
   "value": "correct"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
