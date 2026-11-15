import re
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

config = TemplateMinerConfig()
config.drain_sim_th = 0.4
miner = TemplateMiner(config=config)

HEADER = re.compile(r"^\d{6} \d{6} \d+ [A-Z]+ [^:]+: (.*)$")

with open("data/raw/HDFS_2k.log", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if i >= 100_000:
            break
        m = HEADER.match(line.strip())
        if m:
            miner.add_log_message(m.group(1))

for c in sorted(miner.drain.clusters, key=lambda c: -c.size):
    print(f"{c.size:>7}  {c.get_template()}")