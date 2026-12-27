from dataclasses import fields, replace

from ..misc.step_tracker import StepTracker
from .dataset_re10k import DatasetRE10k, DatasetRE10kCfgWrapper
from .types import Stage
from .view_sampler import get_view_sampler
from .view_sampler.view_sampler_evaluation import ViewSamplerEvaluationCfg

DATASETS = {
    "re10k": DatasetRE10k,
}

DatasetCfgWrapper = DatasetRE10kCfgWrapper


def get_datasets(
    cfgs: list[DatasetCfgWrapper],
    stage: Stage,
    step_tracker: StepTracker | None,
) -> list[DatasetRE10k]:
    datasets = []
    for wrapper in cfgs:
        (field,) = fields(type(wrapper))
        cfg = getattr(wrapper, field.name)

        # A copy, since dynamic-view training changes the view counts.
        view_sampler_cfg = replace(cfg.view_sampler)
        if stage == "val":
            # Validate on the same scenes and views every time.
            view_sampler_cfg = ViewSamplerEvaluationCfg(
                name="evaluation",
                index_path=cfg.validation_index_path,
                num_context_views=cfg.view_sampler.num_context_views,
            )
        view_sampler = get_view_sampler(view_sampler_cfg, stage, step_tracker)
        datasets.append(DATASETS[cfg.name](cfg, stage, view_sampler))
    return datasets
