mkdir -p /root/autodl-tmp/{tmp,pip-cache,xdg-cache,isaac-user,conda-envs}
cd /root/autodl-tmp

curl -LO https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /root/autodl-tmp/miniconda3

source /root/autodl-tmp/miniconda3/bin/activate
conda create -p /root/autodl-tmp/conda-envs/badmintonlab python=3.11 -y
conda activate /root/autodl-tmp/conda-envs/badmintonlab

每次安装和运行前设置这些路径，避免缓存再次写进系统盘：

export TMPDIR=/root/autodl-tmp/tmp
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache
export XDG_CACHE_HOME=/root/autodl-tmp/xdg-cache
export OMNI_USER_PATH=/root/autodl-tmp/isaac-user

随后在这个新环境中安装 PyTorch、Isaac Sim 与 Isaac Lab。安装时保留 --no-cache-dir：


python -m pip install --no-cache-dir torch==2.7.0 torchvision==0.22.0 \
    -f https://mirrors.aliyun.com/pytorch-wheels/cu128/

python -m pip install --no-cache-dir "isaacsim[all,extscache]==5.1.0" \
    --extra-index-url https://pypi.nvidia.com

cd /root/autodl-tmp
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install rsl-rl

git config --global url."git@github.com:".insteadOf "https://github.com/"