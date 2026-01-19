import phagehostlearn_processing as phlp
import phagehostlearn_features as phlf
import random
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import phagehostlearn_utils as phlu
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from xgboost import XGBClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, auc, precision_recall_curve, roc_curve
import json
import os
import logging
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--phage_fasta_path', type=str, help='Path to phage fasta directory')
parser.add_argument('--host_fasta_path', type=str, help='Path to host fasta directory')
parser.add_argument('--general_path', type=str, help='Path to general directory')
parser.add_argument('--data_suffix', type=str, help='Suffix to add to saved files')
parser.add_argument("--predictor_path", type=str, help="Path to predictor")
parser.add_argument('--pfam_path', type=str, default='RBPdetect_phageRBPs.hmm', help='Path to pfam database')
parser.add_argument('--xgb_path', type=str, default='RBPdetect_xgb_hmm.json', help='Path to xgb model')
parser.add_argument('--phanotate_path', type=str, default='phanotate.py', help='Path to phanotate.py')
parser.add_argument('--hmmer_path', type=str, default='.', help='Path to hmmer binary')
parser.add_argument('--kaptive_database_path', type=str, default='./data/Klebsiella_k_locus_primary_reference.gbk', help='Path to kaptive database')
parser.add_argument('--zero_out_nan', action='store_true', help='If true, zero out nan values in interaction matrix. If false, leave them alone.')
parser.add_argument('--use_gpu', action='store_true', help='Use GPU for training')
parser.add_argument('--cpus', type=int, default=1, help='Number of CPUs to use for training')
# parser.add_argument('--seed', type=int, default=42, help='Random seed')

args = parser.parse_args()

phage_genomes_path = args.phage_fasta_path
bact_genomes_path = args.host_fasta_path
general_path = args.general_path
data_suffix = args.data_suffix
predictor_path = args.predictor_path if args.predictor_path else general_path + f"/phagehostlearn_predictor_{data_suffix}.json"
pfam_path = args.pfam_path
xgb_path = args.xgb_path
phanotate_path = args.phanotate_path
hmmer_path = args.hmmer_path
kaptive_database_path = args.kaptive_database_path
zero_out_nan = args.zero_out_nan
use_gpu = args.use_gpu
cpus = args.cpus

torch.set_num_threads(cpus)


os.makedirs(general_path, exist_ok=True)
results_path = f'{general_path}/eval_results'
gene_embeddings_path = general_path+'/phage_protein_embeddings'+data_suffix+'.csv'

log_file = f'{general_path}/phagehostlearn_inference_{data_suffix}.log'
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logging.info('Processing phage genomes with PHANOTATE...')
phlp.phanotate_processing(general_path, phage_genomes_path, phanotate_path, data_suffix=data_suffix)

logging.info('Computing protein embeddings... (this can take a while on a CPU)')
phlp.compute_protein_embeddings(general_path, data_suffix=data_suffix)

logging.info('Detecting RBPs with PhageRBPdetect...')
phlp.phageRBPdetect(general_path, pfam_path, hmmer_path, xgb_path, gene_embeddings_path, data_suffix=data_suffix)

logging.info('Processing bacterial genomes with Kaptive...')
phlp.process_bacterial_genomes(general_path, bact_genomes_path, kaptive_database_path, data_suffix=data_suffix)

try:
    logging.info(f"'Computing ESM2 RBP embeddings... (this can take a while on a CPU, using {'GPU' if use_gpu else 'CPU'})")
    phlf.compute_esm2_embeddings_rbp(general_path, data_suffix=data_suffix, use_gpu_if_available=use_gpu)
except torch.cuda.OutOfMemoryError as e:
    logging.info("GPU out of memory, trying CPU")
    torch.cuda.empty_cache()
    phlf.compute_esm2_embeddings_rbp(general_path, data_suffix=data_suffix, use_gpu_if_available=False)
try:
    logging.info(f"Computing ESM2 loci embeddings... (this can take a while on a CPU), using {'GPU' if use_gpu else 'CPU'}")
    phlf.compute_esm2_embeddings_loci(general_path, data_suffix=data_suffix, use_gpu_if_available=use_gpu)
except torch.cuda.OutOfMemoryError as e:
    logging.info("GPU out of memory, trying CPU")
    torch.cuda.empty_cache()
    phlf.compute_esm2_embeddings_loci(general_path, data_suffix=data_suffix, use_gpu_if_available=False)

rbp_embeddings_path = general_path+'/esm2_embeddings_rbp'+data_suffix+'.csv'
loci_embeddings_path = general_path+'/esm2_embeddings_loci'+data_suffix+'.csv'

logging.info('Constructing feature matrices...')

features_esm2, groups_bact = phlf.construct_feature_matrices(general_path, data_suffix, loci_embeddings_path, rbp_embeddings_path, mode='test')

logging.info('Predicting phage-host interactions...')
logging.info(f"Using predictor {predictor_path}")

# Load the XGBoost model and make predictions
xgb = XGBClassifier()
xgb.load_model(predictor_path)
scores_xgb = xgb.predict_proba(features_esm2)[:,1]

# save prediction scores in an interaction matrix
groups_bact = np.asarray(groups_bact)
loci_embeddings = pd.read_csv(loci_embeddings_path)
rbp_embeddings = pd.read_csv(rbp_embeddings_path)
bacteria = list(loci_embeddings['accession'])
phages = list(set(rbp_embeddings['phage_ID']))

score_matrix = np.zeros((len(bacteria), len(phages)))
for i, group in enumerate(list(set(groups_bact))):
    #scores_this_group = scores[groups_bact == group]
    scores_this_group = scores_xgb[groups_bact == group]
    score_matrix[i, :] = scores_this_group
results = pd.DataFrame(score_matrix, index=bacteria, columns=phages)
results.to_csv(general_path+'/prediction_results'+data_suffix+'.csv')

# rank the phages per bacterium
ranked = {}
for group in list(set(groups_bact)):
    scores_this_group = scores_xgb[groups_bact == group]
    ranked_phages = [(x, y) for y, x in sorted(zip(scores_this_group, phages), reverse=True)]
    ranked[bacteria[group]] = ranked_phages

# save results
with open(general_path+'/ranked_results'+data_suffix+'.pickle', 'wb') as f:
    pickle.dump(ranked, f)

logging.info('Done!')