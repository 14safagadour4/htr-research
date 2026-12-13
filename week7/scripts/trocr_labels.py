def verify_labels(processor, labels):
    tokenizer = getattr(processor, "tokenizer", processor)
    special_ids = {
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.unk_token_id,
        tokenizer.mask_token_id,
    }
    failures = []
    for label in labels:
        ids = tokenizer(label, add_special_tokens=False).input_ids
        content = [token_id for token_id in ids if token_id not in special_ids]
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        if not content or tokenizer.unk_token_id in ids or decoded != label:
            failures.append((label, ids, decoded))
    return failures


def encode_label_ids(tokenizer, label, max_length):
    token_ids = tokenizer(label, add_special_tokens=False).input_ids
    decoded = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    if not token_ids or tokenizer.unk_token_id in token_ids or decoded != label:
        raise ValueError(f"Tokenizer cannot represent label {label!r}: {token_ids}")
    if max_length < 2:
        raise ValueError("max_length must leave room for a character and EOS token.")

    token_ids = token_ids[: max_length - 1]
    token_ids.append(tokenizer.eos_token_id)
    token_ids.extend([tokenizer.pad_token_id] * (max_length - len(token_ids)))
    return token_ids
