# Reuse and citation

[Home](../README.md) · [License text](../LICENSE) · [Citation metadata](../CITATION.cff) · [Contributing](../CONTRIBUTING.md)

## What the MIT license covers

The project's original source code and documentation, including the tutorial code, lesson text and website code, are available under the [MIT License](../LICENSE). Keep the copyright and permission notice with copies or substantial portions. The same scope applies inside downloadable bundles. An explicit file-level notice takes precedence for that file.

| Material | How to use it |
|---|---|
| Lab source code and text | Use, modify and redistribute under MIT. Include the notice. |
| Recorded trajectories, training data, scores, weights, rendered frames and videos | You can download these project artifacts to run the documented exercises, inspect predictions and verify the results. No blanket MIT grant for the underlying data, media or models is intended. Check for a separate grant or [ask the maintainer](https://github.com/LHappyCureall/physical-ai-simulation-lab/issues) before republishing them. Link to the original artifact when sharing a result. |
| Third-party software, simulator content, robot descriptions and assets | Their respective terms apply. Obtain required components from their providers. See the [Franka setup](PANDA.md) and the instructions for the specific experiment. |

A folder may mix different kinds of material. For instance, the script that scores a trace and the trace it reads fall in different rows above. The project does not grant rights to third-party names or logos.

## Cite a reproducible result

Use **Cite this repository** on GitHub or the [CFF file](../CITATION.cff). Citation is appreciated for research use. It is separate from preserving the MIT notice.

```bibtex
@software{physical_ai_simulation_lab,
  author  = {{LHappyCureall}},
  title   = {{Physical AI Simulation Lab}},
  url     = {https://github.com/LHappyCureall/physical-ai-simulation-lab},
  license = {MIT}
}
```

For a paper, add the exact commit (`git rev-parse HEAD`) and access date to your record. Give a permanent link by opening the result file on GitHub and pressing **y**. State which simulator run, held-out layouts and thresholds you used. Experiment numbers describe studies within this repository. They do not identify a software release.

For example, report “V46 and V48 on the V48 set of 104 paired layouts, 10 mm final goal tolerance, 20 mm maximum neighbor displacement at 240 Hz, archived trace rescore” with the [protocol](RETURN_PROTOCOL.md) and a permanent link to the [scores](../reference/return/scores/paired.json). This distinguishes rescoring a recording from running a fresh simulation.

## 中文说明

本项目自有代码和文档采用 MIT 许可，复制或分发时请保留版权与许可声明。仿真轨迹、数据集、结果数据、模型权重、截图和视频可下载用于复现实验，未统一按 MIT 授权再分发。第三方软件和资产遵循各自条款。引用研究结果时，请附提交哈希、实验编号、测试布局和判据，注明是离线复算还是重新运行仿真。
