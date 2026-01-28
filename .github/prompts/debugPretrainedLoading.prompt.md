---
name: debugPretrainedLoading
description: Debug and fix pretrained parameter loading with mismatched key names
argument-hint: model class name and pretrained checkpoint path
---

You are helping debug why pretrained parameters are not loading correctly into a model.

Follow these steps systematically:

1. **Verify Loading Call Exists**
   - Check if the model initialization code includes a call to load pretrained parameters
   - Look for methods like `load_param()`, `load_state_dict()`, or similar
   - Verify all model components (base networks, aggregation networks, etc.) have loading calls

2. **Inspect Pretrained Checkpoint Structure**
   - Load the pretrained checkpoint as a dictionary
   - Print the parameter keys to understand the naming convention
   - Note any special structures (e.g., `.BN.`, `.IN.`, module prefixes, etc.)
   - Check parameter shapes for relevant layers

3. **Compare Model State Dict**
   - Get the model's `state_dict()` keys
   - Compare them with the pretrained checkpoint keys
   - Identify naming mismatches:
     - Different prefixes (e.g., `module.`, `base.`)
     - Different layer structures (e.g., `bn1.BN.weight` vs `bn1.weight`)
     - Missing or extra components

4. **Implement Key Mapping Logic**
   - Update the `load_param()` method to handle key name transformations
   - Common transformations:
     - Remove/add prefixes
     - Map composite structures (e.g., `.BN.` → `.`)
     - Skip incompatible keys (e.g., `.IN.` layers if not present)
   - Add shape checking before copying parameters
   - Include error handling for mismatched shapes

5. **Validate Loading Success**
   - Add logging to count successfully loaded parameters
   - Verify loaded parameters have non-random values (check mean/std)
   - Test a few specific parameters to confirm proper loading

Provide clear explanations of:
- What key mismatches were found
- Why they occurred (architectural differences)
- How the mapping logic resolves them
- Verification that parameters are now correctly loaded
