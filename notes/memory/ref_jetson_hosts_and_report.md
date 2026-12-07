---
name: ref-jetson-hosts-and-report
description: "Jetson Thor/Orin host addresses, access method, model/script locations and the 测评报告 Claude Doc link"
type: reference
---

- Thor (SM 110a, JetPack R38.2, CUDA 13.2, 128 GB): `<user>@<Thor 主机>`; ORT 1.21 custom build needs env from `~/bw_profile/ddr/launch.sh` (LD_LIBRARY_PATH under ~/BEV/onnxruntime1/...); nsys 2025.6.3, ncu /opt/nvidia/nsight-compute/2026.1.0/ncu; TRT engines in `~/<engine 目录>/` (`<内部模型 A>`.engine works, `<内部模型 B>`*.engine crash = Myelin bug).
- Orin (SM 87, R36.4.4, CUDA 12.6, 64 GB): `<user>@<Orin 主机>`; ORT 1.24 pip (python3.10 ~/.local); nsys 2024.5.4, ncu /usr/local/cuda-12.6/bin/ncu; `~/<内部模型 A>.engine`.
- Access from Windows: `wsl -d Ubuntu-22.04` + `sshpass -p <pw> ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no`. Write scripts to the scratchpad and pipe through `tr -d '\r'` before running in WSL.
- Models (ONNX, weights embedded): ~/bw_profile/{`<内部模型 A>`,`<内部模型 B>`}.onnx on both; `<内部模型 A>` weights 385 MB fp32, `<内部模型 B>` 517 MB.
- Bandwidth scripts + raw outputs: ~/bw_profile/ddr/ (out/ has tegrastats logs, nsys sqlite, ncu csv, summary_<dev>.json).
- Report doc (Thor / Orin 模型测评报告, sections 一–十): `<artifact 链接,未公开>` — section 十 = 内存带宽实测 (2026-11-13), see [project-jetson-ddr-bandwidth](project_jetson_ddr_bandwidth.md).
