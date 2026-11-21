
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "intfloat/multilingual-e5-small"

# Load tokenizer and pretrained encoder
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME)

# Freeze encoder parameters
for parameter in encoder.parameters():
    parameter.requires_grad = False

encoder.eval()

# One sample prompt-response pair
text = (
    "query: "
    "Prompt: How can I learn Python? "
    "Response: Start with small projects and practice daily."
)

# Convert text into tokens
tokens = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=512,
)

# Generate embeddings without tracking gradients
with torch.no_grad():
    outputs = encoder(**tokens)

# Mean pooling over non-padding tokens
mask = tokens["attention_mask"].unsqueeze(-1)
embeddings = outputs.last_hidden_state

pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1)

# Normalize embedding
pooled = F.normalize(pooled, p=2, dim=1)

print("Embedding shape:", pooled.shape)
print("Encoder frozen:", not any(
    p.requires_grad for p in encoder.parameters()
))
print("First 5 embedding values:", pooled[0, :5])

