# Tasks

Choose [Countdown-4](countdown/README.md), [DAPO Math 17K](dapo_math_17k/README.md), [INTELLECT-3 RL Math](intellect_3_rl_math/README.md), [GSM8K](gsm8k/README.md) or [Reverse Text](reverse_text/README.md). Training scripts live in `tasks/<task>/<hardware>/`. Run commands from the repository root inside the [Miles container](../README.md#environment).

## RTX PRO 6000 setup

Training and rollouts share one GPU. DAPO Math 17K and GSM8K use Transformer Engine 2.18.0 on this hardware. Install it once per container if needed.

```bash
TE_SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
MAX_JOBS=4 CPATH="${TE_SITE_PACKAGES}/nvidia/cudnn/include:${TE_SITE_PACKAGES}/nvidia/nccl/include${CPATH:+:${CPATH}}" \
    python -m pip install --upgrade --no-cache-dir --no-build-isolation --no-deps \
    "transformer_engine==2.18.0" "transformer_engine_cu13==2.18.0" "transformer_engine_torch==2.18.0"
```

## H200 setup

Countdown-4, DAPO Math 17K, INTELLECT-3 RL Math and Reverse Text use [upstream Miles](https://github.com/radixark/miles/tree/main) with the matching Megatron-LM and [SGLang](https://github.com/sgl-project/sglang/tree/sglang-miles) builds. To install or switch to upstream `main`, run the following in the container.

```bash
upstream=https://github.com/radixark/miles.git
if [[ -d /root/miles/.git ]]; then
    git -C /root/miles fetch "$upstream" main &&
        git -C /root/miles switch --detach FETCH_HEAD
else
    git clone --depth 1 --branch main "$upstream" /root/miles
fi
```
