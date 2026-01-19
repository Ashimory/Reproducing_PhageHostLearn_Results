import shutil
from sklearn.model_selection import LeaveOneGroupOut
import numpy as np
import logging
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from xgboost import XGBClassifier
import pickle
from sklearn.metrics import roc_auc_score, auc, precision_recall_curve, roc_curve
import matplotlib.pyplot as plt
import os
from Bio import Align, SeqIO
import json
import argparse
import phagehostlearn_features as phlf
import phagehostlearn_processing as phlp
import subprocess
import torch

# -----------------------------------------------------Currently unused----------------------------------------------------

def pairwise_alignment(seq_list, align_type="protein"):
    # Function that does a pairwise alignment of a list of sequences. Adapted from the original repository's Julia implementation.
    # See analysis_notebooks/models/pairwise_alignment.jl in the original repository.
    # Needs biopython 1.81 for counts()
    
    # Define aligner.
    if align_type == "dna":
        substitution_matrix = Align.substitution_matrices.load("NUC.4.4") # EDNAFULL
    elif align_type == "protein":
        substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    else:
        raise ValueError("align_type must be either 'dna' or 'protein'")
    aligner = Align.PairwiseAligner(open_gap_score = -5, extend_gap_score = -1, mode = "local", substitution_matrix = substitution_matrix)
    # aligner = Align.PairwiseAligner(open_gap_score = -5, extend_gap_score = -1, mode = "global", substitution_matrix = substitution_matrix)
    
    score_mat = np.zeros((len(seq_list), len(seq_list)))
    for i in tqdm(range(len(seq_list))):
        score_mat[i,i] = 1
        for j in tqdm(range(i+1, len(seq_list)), leave=False):
            try:
                s1, s2 = seq_list[i].upper(), seq_list[j].upper()
                alignments = aligner.align(s1, s2)
            except Exception as e:
                # print(seq_list[i])
                # print(seq_list[j])
                raise e
            best_alignment = next(alignments)
            score_mat[i,j] = best_alignment.counts().identities / best_alignment.length
            score_mat[j,i] = score_mat[i,j]

    return score_mat

def calc_score_matrix_from_locibase(locibase_path, general_path):
    # Function that does a pairwise alignment of two sequences in a Locibase file. Adapted from the original repository's Julia implementation.
    with open(locibase_path) as f:
        locibase = json.load(f)
    organisms = [] # just for sanity check, not really needed
    seq_list = []
    for k, v in locibase.items():
        organisms.append(k)
        seq_list.append("".join(v))
    matrix = pairwise_alignment(seq_list, align_type="protein")
    
    # np.savetxt(general_path+'/all_loci_score_matrix.txt', matrix, delimiter='\t')
    return matrix

def calc_score_matrix_from_fasta(fasta_path, general_path, align_type="dna"):
    # Function that does a pairwise alignment of two sequences in a fasta file. Adapted from the original repository's Julia implementation.
    seq_list = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq_list.append(str(record.seq))
    # print(seq_list)
    matrix = pairwise_alignment(seq_list, align_type=align_type)
    
    np.savetxt(general_path+'/all_loci_score_matrix.txt', matrix, delimiter='\t')
    return matrix

# matrix = np.loadtxt(general_path+'/all_loci_score_matrix.txt', delimiter='\t')
# threshold = 0.995
# threshold_str='995'
# group_i = 0
# new_groups = [np.nan] * len(groups_loci)
# for i in range(matrix.shape[0]):
#     cluster = np.where(matrix[i,:] >= threshold)[0]
#     oldgroups_i = [k for k, x in enumerate(groups_loci) if x in cluster]
#     if np.isnan(new_groups[groups_loci.index(i)]):
#         for ogi in oldgroups_i:
#             new_groups[ogi] = group_i
#         group_i += 1
# groups_loci = new_groups
# logging.info('Number of unique groups: ', len(set(groups_loci)))

# ---------------------------------------------------------------------------------------------------------

def capitalize_fasta_sequences(fasta_file):
    records = list(SeqIO.parse(fasta_file, "fasta"))
    for record in records:
        record.seq = record.seq.upper()
    SeqIO.write(records, fasta_file.split(".")[0] + "_capitalized.fasta", "fasta")


def pairwise_alignment_julia(file_name, align_type, project_dir, n_threads='6'):
    """
    Input:
    - file_name: string of path to the FASTA file to loop over
    - align_type: type of alignment to execute ('DNA' or 'protein')
    - project_dir: project directory with julia file in it
    - n_threads: number of threads to use for multithreading (as string; default=6)
    
    Output:
    - a score matrix of pairwise ID%, named file_name + '_score_matrix.txt'

    Remark: first run the alias command once in therminal to enable julia from command line!
    """
    #alias_command = 'sudo ln -fs julia="/Applications/Julia-1.6.app/Contents/Resources/julia/bin/julia" /usr/local/bin/julia'
    threads_command = 'export JULIA_NUM_THREADS=' + n_threads
    cd_command = 'cd ' + project_dir
    pw_command = 'julia pairwise_alignment.jl ' + file_name + ' ' + align_type
    command = threads_command + '; ' + cd_command + '; ' + pw_command
    ssprocess = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ssout, sserr = ssprocess.communicate()
    
    return ssout, sserr

def cluster_loci(matrix, groups_loci, threshold=0.995):
    group_i = 0
    new_groups = [np.nan] * len(groups_loci)
    for i in range(matrix.shape[0]):
        cluster = np.where(matrix[i,:] >= threshold)[0]
        oldgroups_i = [k for k, x in enumerate(groups_loci) if x in cluster]
        if np.isnan(new_groups[groups_loci.index(i)]):
            for ogi in oldgroups_i:
                new_groups[ogi] = group_i
            group_i += 1
    groups_loci = new_groups
    return groups_loci, len(set(groups_loci))

def logocv(features_esm2, labels, groups_loci, threshold, results_path, data_suffix='', cpus=1):

    threshold_str = str(int(threshold*1000)) if threshold else str(int(threshold))

    logo = LeaveOneGroupOut()
    scores_lan = []
    label_list = []
    labels = np.asarray(labels)
    pbar = tqdm(total=len(set(groups_loci)))
    with logging_redirect_tqdm():
        for train_index, test_index in logo.split(features_esm2, labels, groups_loci):
            #logging.info(test_index)
            # get the training and test data
            Xlan_train, Xlan_test = features_esm2[train_index], features_esm2[test_index]
            y_train, y_test = labels[train_index], labels[test_index]
            imbalance = sum([1 for i in y_train if i==1]) / sum([1 for i in y_train if i==0])

            ## ESM-2 EMBEDDINGS: XGBoost model
            xgb = XGBClassifier(scale_pos_weight=1/imbalance, learning_rate=0.3, n_estimators=250, max_depth=7,
                                n_jobs=cpus, eval_metric='logloss', use_label_encoder=False)
            xgb.fit(Xlan_train, y_train)
            score_xgb = xgb.predict_proba(Xlan_test)[:,1]
            scores_lan.append(score_xgb)
            
            # save labels for later
            label_list.append(y_test)
            
            # pbar update
            pbar.update(1)
        pbar.close()

        logo_results = {'labels': label_list, 'scores_language': scores_lan}   
        with open(results_path+f'/combined_logocv_results_{threshold_str}_{data_suffix}.pickle', 'wb') as f:
            pickle.dump(logo_results, f)

        logging.info('Done LOGOCV! Plotting...')

        # # read results
        # with open(results_path+'/logocv/combined_logocv_results_v34_'+threshold_str+'.pickle', 'rb') as f:
        #     logo_results = pickle.load(f)
        # scores_lan = logo_results['scores_language']
        # label_list = logo_results['labels']

        # compute performance
        rqueries_lan = []
        for i in range(len(set(groups_loci))):
            score_lan = scores_lan[i]
            y_test = label_list[i]
            try:
                    roc_auc = roc_auc_score(y_test, score_lan)
                    ranked_lan = [x for _, x in sorted(zip(score_lan, y_test), reverse=True)]
                    rqueries_lan.append(ranked_lan)
            except:
                pass

        labels = np.concatenate(label_list).ravel()
        scoreslr = np.concatenate(scores_lan).ravel()

        fig, ax = plt.subplots(figsize=(10,8))
        fpr, tpr, thrs = roc_curve(labels, scoreslr)
        rauclr = round(auc(fpr, tpr), 3)
        ax.plot(fpr, tpr, c='#124559', linewidth=2.5, label='ESM-2 + XGBoost (AUC= '+str(rauclr)+')')
        ax.set_xlabel('False positive rate', size=24)
        ax.set_ylabel('True positive rate', size=24)
        ax.legend(loc=4, prop={'size': 20})
        ax.grid(True, linestyle=':')
        ax.yaxis.set_tick_params(labelsize = 14)
        ax.xaxis.set_tick_params(labelsize = 14)
        fig.savefig(results_path+f'/logocv_rocauc_{threshold_str}_{data_suffix}.png', dpi=400)
        fig.savefig(results_path+f'/logocv_rocauc_svg_{threshold_str}_{data_suffix}.svg', format='svg', dpi=400)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--phl_path', type=str, help='Path to phagehostlearn repository root')
    parser.add_argument('--phage_fasta_path', type=str, help='Path to phage fasta directory')
    parser.add_argument('--host_fasta_path', type=str, help='Path to host fasta directory')
    parser.add_argument('--interactions_path', type=str, help='Path to interaction matrix')
    parser.add_argument('--interactions_delimiter', type=str, default=',', help=' (Optional) Delimiter for interaction matrix')
    parser.add_argument('--general_path', type=str, help='Path to general directory')
    parser.add_argument('--data_suffix', type=str, help='Suffix to add to saved files')
    parser.add_argument('--generate_features', action='store_true', help='Whether to generate features or not')
    parser.add_argument('--pfam_path', type=str, default='RBPdetect_phageRBPs.hmm', help=' Path to pfam database')
    parser.add_argument('--xgb_path', type=str, default='RBPdetect_xgb_hmm.json', help='Path to xgb model')
    parser.add_argument('--phanotate_path', type=str, default='phanotate.py', help=' Path to phanotate.py')
    parser.add_argument('--hmmer_path', type=str, default='.', help=' Path to hmmer binary')
    parser.add_argument('--kaptive_database_path', type=str, default='./data/Klebsiella_k_locus_primary_reference.gbk', help=' Path to kaptive database')
    parser.add_argument('--thresholds', type=str, default="1", help='Similarity thresholds for clustering, default is 1')
    parser.add_argument('--zero_out_nan', action='store_true', help='If true, zero out nan values in interaction matrix. If false, leave them alone.')
    parser.add_argument('--use_gpu', action='store_true', help='Use GPU for training')
    parser.add_argument('--cpus', type=int, default=1, help='Number of cpus to use')
    # parser.add_argument('--biopython_align', action='store_true', help='Use biopython for pairwise alignments. Needs biopython 1.81 or later.')

    args = parser.parse_args()

    phl_path = args.phl_path
    thresholds = args.thresholds
    phage_genomes_path = args.phage_fasta_path
    bact_genomes_path = args.host_fasta_path
    interactions_path = args.interactions_path
    interactions_delimiter = args.interactions_delimiter
    general_path = args.general_path
    data_suffix = args.data_suffix
    generate_features = args.generate_features
    pfam_path = args.pfam_path
    xgb_path = args.xgb_path
    phanotate_path = args.phanotate_path
    hmmer_path = args.hmmer_path
    kaptive_database_path = args.kaptive_database_path
    zero_out_nan = args.zero_out_nan
    use_gpu = args.use_gpu
    cpus = args.cpus
    torch.set_num_threads(cpus)

    log_file = f'{general_path}/phagehostlearn_logocv_{data_suffix}_{thresholds}.log'
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    gene_embeddings_path = general_path+'/phage_protein_embeddings'+data_suffix+'.csv'
    rbp_embeddings_path = general_path+'/esm2_embeddings_rbp'+data_suffix+'.csv'
    loci_embeddings_path = general_path+'/esm2_embeddings_loci'+data_suffix+'.csv'
    results_path = f'{general_path}/eval_results/logocv_{data_suffix}'
    os.makedirs(results_path, exist_ok=True)

    with logging_redirect_tqdm():
        if generate_features:
            logging.info('Processing phage genomes with PHANOTATE...')
            phlp.phanotate_processing(general_path, phage_genomes_path, phanotate_path, data_suffix=data_suffix)

            logging.info('Computing protein embeddings... (this can take a while on a CPU)')
            phlp.compute_protein_embeddings(general_path, data_suffix=data_suffix)

            logging.info('Detecting RBPs with PhageRBPdetect...')
            phlp.phageRBPdetect(general_path, pfam_path, hmmer_path, xgb_path, gene_embeddings_path, data_suffix=data_suffix)

            logging.info('Processing bacterial genomes with Kaptive...')
            phlp.process_bacterial_genomes(general_path, bact_genomes_path, kaptive_database_path, data_suffix=data_suffix)
            shutil.copy(f"{general_path}/kaptive_results_all_loci.fasta", f"{general_path}/kaptive_results_all_loci{data_suffix}.fasta")
            

            logging.info('Processing the interaction matrix...')

            if interactions_path.endswith('.xlsx'):
                phlp.process_interactions(general_path, interactions_path, data_suffix=data_suffix)
            else:
                import csv
                with open(interactions_path, 'r', newline='') as f:
                    reader = csv.reader(f, delimiter=interactions_delimiter)
                    with open(general_path+'/phage_host_interactions'+data_suffix+'.csv', 'w') as f2:
                        writer = csv.writer(f2, delimiter=',')
                        for i, row in enumerate(reader):
                            if i == 0:
                                logging.info(", ".join(row[:5]) + ", [...] will be treated as header")
                            else:
                                if not zero_out_nan:
                                    row = [row[0]] + [1 if i and int(float(i)) > 0 else i for i in row[1:]]
                                else:
                                    row = [row[0]] + [1 if i and int(float(i)) > 0 else 0 for i in row[1:]] # if interaction data is missing, assume no interaction
                            writer.writerow(row)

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

            logging.info('Constructing feature matrices...')
            features_esm2, labels, groups_loci, groups_phage = phlf.construct_feature_matrices(general_path, 
                                                                                    data_suffix, loci_embeddings_path, 
                                                                                    rbp_embeddings_path)
            
            logging.info("Calculating score matrix")
            kaptive_fasta = general_path+f'/kaptive_results_all_loci{data_suffix}.fasta'
            # matrix = calc_score_matrix_from_fasta(kaptive_fasta, general_path, align_type="dna")
            # TODO: doing this is not very scalable. In the future, processing steps like capitalizing fasta sequences shuld probably be done beforehand.
            capitalize_fasta_sequences(kaptive_fasta)
            capitalized_kaptive_fasta = kaptive_fasta.replace('.fasta', '_capitalized.fasta')
            out, err = pairwise_alignment_julia(capitalized_kaptive_fasta, "DNA", phl_path+"/analysis_notebooks/exploration", n_threads=str(cpus))
            logging.info(out)
            if err:
                logging.error(err)
                raise Exception("Pairwise alignment failed")

            matrix = np.loadtxt(capitalized_kaptive_fasta+'_score_matrix.txt', delimiter='\t')

        if "," in thresholds:
            thresholds = [float(i.strip()) for i in thresholds.split(",")]
        else:
            thresholds = [float(thresholds)]

        logging.info(f'Running LOGOCV with thresholds: {thresholds}')

        for threshold in thresholds:
            logging.info(f'Threshold: {threshold}')
            logging.info('Clustering loci...')
            clustered_groups_loci, n_loci = cluster_loci(matrix, groups_loci, threshold=threshold)

            logging.info(f'Number of unique groups: {n_loci}')

            logging.info('Running LOGOCV...')
            logocv(features_esm2, labels, clustered_groups_loci, threshold, results_path, data_suffix, cpus)

        logging.info('Done!')
    
    