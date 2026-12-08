"""Public defaults and deployment identities supplied by the operator."""

import os
from pathlib import Path
import re


BASE = Path('/home/ubuntu/cfpb-laya-runner')
KAGGLE_OWNER = os.environ.get('CFPB_KAGGLE_OWNER', 'research-owner')
if not re.fullmatch('[A-Za-z0-9_-]+', KAGGLE_OWNER):
    raise ValueError('CFPB_KAGGLE_OWNER must be a Kaggle account slug')

VPS_HOSTNAME = os.environ.get('CFPB_VPS_HOSTNAME', '')
CHECKPOINT_HOST = os.environ.get('CFPB_CHECKPOINT_HOST', '')
WORKER_REF = f'{KAGGLE_OWNER}/cfpb-neural-v1-unattended-worker'
ACCESS_DATASET = f'{KAGGLE_OWNER}/cfpb-checkpoint-access-v1'
HISTORICAL_NOTEBOOK = f'{KAGGLE_OWNER}/cfpb-frozen-protocol-laya-ce-seed-17'
