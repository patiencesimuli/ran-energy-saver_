# VM, OAI and FlexRIC: the checklist

These steps need your own cloud account, so only you can do them. Follow the official guides for the exact commands, because they change between versions. Write down every fix you make, for the README and your article.

## 1. Rent the VM (about 30 minutes)

- Ubuntu 22.04, 8 vCPU, 16–32 GB RAM, 100 GB disk (any provider: AWS, GCP, Azure, Hetzner).
- Add your SSH key. Open ports 22 (SSH), and 3000 (Grafana) only from your own IP.
- **Set a billing alert first.** Stop the VM when you're not using it.
- Install the basics: `sudo apt update && sudo apt install -y git build-essential cmake python3-pip docker.io docker-compose-v2`, then add yourself to the docker group and log in again.

## 2. OAI 5G core (about 1 hour)

- Follow OAI's "OAI CN5G" tutorial (in the openairinterface5g repo: `doc/NR_SA_Tutorial_OAI_CN5G.md`).
- Done when `docker ps` shows every core container as healthy.

## 3. gNB and UE in rfsim (about 2 hours)

- Clone `openairinterface5g`, build the gNB and nrUE **with the E2 agent enabled** (the build flag is in the FlexRIC/OAI docs for your version).
- Run the gNB and UE with `--rfsim`. Done when you can ping through the UE's tunnel interface (`oaitun_ue1`).

## 4. FlexRIC (about 1 hour)

- Clone FlexRIC. Check out the version that matches your OAI build's E2AP and KPM versions; the FlexRIC README lists the pairs.
- Build and install the service models. Done when the near-RT RIC starts and the gNB connects to it.

## 5. KPM monitor (about 30 minutes)

- Start the RIC, then the gNB and UE, then the KPM monitor xApp. Done when it prints PRB and throughput measurements.
- Take a screenshot for the README.

## 6. Plug in this project

- Copy this folder to the VM. Run `python run_all.py` (or copy your `models/` folder over).
- `cd monitoring && docker compose up -d --build`
- Pipe the KPM monitor into the bridge (see [xapp.md](xapp.md)).
- Screenshot the decisions and the Grafana dashboard.
