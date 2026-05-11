import torch

def sample_top_p(logits: torch.Tensor, top_p: float, temperature: float = 1.0):
    if temperature > 0:
        logits = logits / temperature
    
    probs = torch.softmax(logits, dim=-1)
    
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
        probs[indices_to_remove] = 0.0
        
        # Renormalize
        probs = probs / probs.sum(dim=-1, keepdim=True)
        
    return torch.multinomial(probs, num_samples=1).item()

