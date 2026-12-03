# RPent 的独立物理场景

一个 DROID worker 可以在同一个 Isaac Sim 5.0 / Isaac Lab 2.2 进程中提供 8 个同任务会话。会话可分别指定 seed、动作、取图时间和结束时间。进程共享 USD stage、RTX 上下文和两台 tiled camera。各环境的机械臂、物体和静态碰撞体都归属对应的物理场景。任务条件从本场景两个物体的 PhysX 接触回调读取法向冲量，再除以物理子步时长得到接触力。GPU PhysX 负责动力学，Isaac Lab 管理器通过 CPU 可读张量取得状态并计算绝对位姿 IK。

每次 RPent 控制步只调用该环境的 `simulate_scene` 和 `fetch_results_scene`，步长为 8 × 1/120 秒。等待模型响应的环境保持在观测时的物理时刻。一个进程按顺序执行进入 Kit 主线程的请求，另一个会话的长工具调用会增加排队时间。六个进程可各自同时处理一个请求。

物理接触数和 found/lost aggregate pairs 的容量均为 2²⁰，每个场景的 heap、碰撞栈和临时缓冲配置分别为 64、64、16 MiB。每个 env 提供左肩和腕部两路 768 × 432 RGB-D。启动使用实时 RTX Performance，并保留办公室和资源原有纹理设置。

### 运行本机 RPent 服务

在此工作区运行以下命令会在物理 GPU 7 启动 6 个 worker，提供最多 48 个会话。worker 启动 Kit 后，首个会话请求才会创建 8 个物理场景。

```bash
cd /mnt/public/yangke
python -B tools/run_robolab_independent_6x8.py --gpu 7 --port 28564
```

训练使用分割工具时，在启动命令末尾添加 `--sam3-endpoint http://127.0.0.1:28520`，指向已运行的 SAM3 服务。服务的缓存位于本机 `cache/robolab`，worker 日志位于 `logs/robolab/independent-6x8`。查看会话容量可运行 `curl -s http://127.0.0.1:28564/health`，观察 `workers_total`、`session_capacity` 和 `active_sessions`。

在其他部署中，将 `RPENT_ROBOLAB_ENVS_PER_WORKER=8` 同时传给 RPent pool manager 及其子进程，并按 GPU 数量设置 `--workers`。使用匹配的 RoboLab 和 RPent 工作树。相同 task 的会话可以分配到同一 worker，各自 reset。跨任务请求需要匹配的 worker 或完全空闲的 worker。原生 HDF5 轨迹录制需要单环境后端，此配置使用 RPent 训练默认的 `record_artifacts=false`。

### 取图与步耗时

RPent 的初始观测、`view_env`、需要新图像的感知工具，或动作后的显式观察会触发取图。物理步只将该 env 标为需要刷新。下次视觉请求在该 env 状态有变化时，把有变化的场景姿态送给 RTX，并刷新共享相机，两路图像按 env 下标读取。相同状态的重复请求复用图像。首次取图含渲染器预热。

测延迟时需要分别使用单环境控制步的墙钟时间和单卡所有 worker 每秒完成的步数。RPent 的一个 `execute_actions` 调用可能包含多个控制步。图像查询频率、编码和全卡负载都会影响这两个指标。
