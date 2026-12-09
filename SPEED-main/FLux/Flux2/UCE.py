import torch
torch.set_grad_enabled(False)
import copy
import time
import json
from pathlib import Path

from safetensors.torch import save_file
if __package__:
    from .flux2_edit_utils import load_projection, collect_embeddings, edit_parser, concept_inputs, validate_uce_scales
else:
    from flux2_edit_utils import load_projection, collect_embeddings, edit_parser, concept_inputs, validate_uce_scales


def UCE(model_id, edit_concepts, guide_concepts, preserve_concepts, erase_scale, preserve_scale, lamb, save_dir, exp_name, torch_dtype, device, max_sequence_length):
    """Fit UCE using the last content token of each supplied string."""
    # Flux2 uses Qwen's stacked hidden states and has no CLIP pooled path.
    start_time = time.time()
    projection = load_projection(model_id, torch_dtype, device)
    uce_module_names = ['context_embedder']
    original_modules = [projection]
    uce_modules = copy.deepcopy(original_modules)
    uce_erase_embeds = collect_embeddings(
        model_id, edit_concepts + guide_concepts + preserve_concepts,
        torch_dtype, device, max_sequence_length, all_tokens=False,
    )
    uce_guide_outputs = {
        text: [uce_erase_embeds[text].double() @ module.weight.double().T
               for module in original_modules]
        for text in dict.fromkeys(guide_concepts + preserve_concepts)
    }
    erase_inputs = torch.cat([uce_erase_embeds[text] for text in edit_concepts]).double().T
    preserve_inputs = (
        torch.cat([uce_erase_embeds[text] for text in preserve_concepts]).double().T
        if preserve_concepts else None
    )

    ###### UCE Algorithm (variables are named according to the paper: https://arxiv.org/abs/2308.14761)
    for module_idx, module in enumerate(original_modules):
        # get original weight of the model
        w_old = module.weight.double()
        
        mat1 = lamb * w_old
        mat2 = lamb * torch.eye(w_old.shape[1], device = device, dtype=torch.float64)  
    
        erase_outputs = torch.cat([uce_guide_outputs[text][module_idx] for text in guide_concepts]).T
        mat1 += erase_scale * (erase_outputs @ erase_inputs.T)
        mat2 += erase_scale * (erase_inputs @ erase_inputs.T)

        if preserve_inputs is not None:
            preserve_outputs = torch.cat([uce_guide_outputs[text][module_idx] for text in preserve_concepts]).T
            mat1 += preserve_scale * (preserve_outputs @ preserve_inputs.T)
            mat2 += preserve_scale * (preserve_inputs @ preserve_inputs.T)
    
    
        # Same UCE normal equations, solved in FP64 for 7680-dimensional Qwen inputs.
        edited = torch.linalg.solve(mat2.T, mat1.T).T.to(torch_dtype)
        if not torch.isfinite(edited).all():
            raise RuntimeError('Non-finite UCE weights; checkpoint was not saved')
        uce_modules[module_idx].weight = torch.nn.Parameter(edited)

    # save the weights
    uce_state_dict = {}
    for name, parameter in zip(uce_module_names, uce_modules):
        uce_state_dict[name+'.weight'] = parameter.weight.detach().cpu().contiguous()
    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_file(uce_state_dict, str(output / f'{exp_name}.safetensors'))
    metadata = dict(method='UCE', model_id=str(model_id), targets=edit_concepts,
                    anchors=guide_concepts, retain=preserve_concepts,
                    token_scope='last_content', layer='context_embedder',
                    erase_scale=erase_scale, preserve_scale=preserve_scale, lamb=lamb,
                    torch_dtype=str(torch_dtype).removeprefix('torch.'),
                    max_sequence_length=max_sequence_length)
    (output / f'{exp_name}.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    end_time = time.time()
    print(f'\n\nErased concepts using UCE\nModel edited in {end_time-start_time} seconds\n')
    
if __name__ == '__main__':
    parser = edit_parser('UCE')
    parser.add_argument('--erase_scale', type=float, default=10)
    parser.add_argument('--preserve_scale', type=float, default=1)
    parser.add_argument('--lamb', type=float, default=0.1)
    args = parser.parse_args()
    validate_uce_scales(parser, args)
    edit_concepts, guide_concepts, preserve_concepts = concept_inputs(args, parser, paired_guides=True)
    UCE(args.model_id, edit_concepts, guide_concepts, preserve_concepts,
        args.erase_scale, args.preserve_scale, args.lamb, args.save_dir,
        args.exp_name, getattr(torch, args.torch_dtype), args.device, args.max_sequence_length)
