"""Build the BF16 Qwen4 trainer while Miles exports FP8 rollout weights."""


def get_qwen4_model_provider(
    pre_process=True, post_process=True, vp_stage=None, *, args
):
    from miles_plugins.models.qwen3_8_next.model_provider import (
        get_qwen3_8_next_model_provider,
    )

    # The Qwen4 spec reads the frozen n-gram table directly from hf_checkpoint
    # as BF16 bytes. Only the trainer should read this table from ref_load.
    return get_qwen3_8_next_model_provider(
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
        args=args.model_copy(update={"hf_checkpoint": args.ref_load}),
    )
