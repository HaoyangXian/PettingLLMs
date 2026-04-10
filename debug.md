# 同一台机器并发运行多个 Ray+vLLM 训练的系统配置

## 问题

在同一台机器上用不同 GPU 同时启动两个训练任务时，第二个训练报错 `pthread_create failed: Resource temporarily unavailable`，Ray worker 无法创建线程导致崩溃。

## 根因排查与修复

### 1. Ray GCS 端口冲突

**现象**：第二个训练的 `ray.init()` 因 GCS 默认端口 6379 被第一个训练占用而失败。

**修复**：在 `pettingllms/utils/ray_utils.py` 中添加 `_find_free_port()` 自动探测空闲端口，通过 `os.environ["RAY_PORT"]` 传递给 Ray。

### 2. `kernel.pid_max` 过低

**原始值**：65535

**修复**：
```bash
sudo sysctl -w kernel.pid_max=4194304
# 永久生效
echo "kernel.pid_max=4194304" | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

### 3. `vm.max_map_count` 过低

**原始值**：262144（单个训练的 memory maps 就占用 ~141000）

**修复**：
```bash
sudo sysctl -w vm.max_map_count=1048576
# 永久生效
echo "vm.max_map_count=1048576" | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

### 4. cgroup `pids.max` 限制（真正的瓶颈）

**原始值**：21626（单个训练就占用 ~14000 线程，第二个训练一启动就超限）

**修复**：
```bash
sudo systemctl set-property user-$(id -u).slice TasksMax=infinity
# 验证
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/pids.max
# 应输出 max
```

## 快速检查命令

```bash
# 查看当前用户线程数
ps -u $(whoami) -L --no-headers | wc -l

# 查看各项限制
cat /proc/sys/kernel/pid_max
cat /proc/sys/vm/max_map_count
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/pids.max
ulimit -u
```
