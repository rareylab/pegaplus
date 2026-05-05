import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from src.plotutils import add_significance_bracket


output = "./results/"
labelArray = []
ml_labelArray = []
manual_labelArray = []
dataArray = []
manual_dataArray = []
ml_dataArray = []
manual_ml_labelArray = []
manual_ml_dataArray = []

modifiedPegasos_dataArray = []
modifiedPegasos_labelArray = []
normalPegasos_dataArray = []
normalPegasos_labelArray = []

normalPegasosDict = {}
modifiedPegasosDict = {}


valuesNormalPegasosDict = []
valuesModifiedPegasosDict = []

with open(f'{output}'"ml_difference_result.csv", "r") as f:
    for line in f:
        if "method_modifiedPegasos" in line:
            splitted = line.strip().split(",")
            tmp = splitted[0]
            tmp = tmp.replace("_descriptor_MorganFingerprint4", "")
            tmp = tmp.replace("_method", "")
            tmp = tmp.replace("_pegasos", "")
            tmp = tmp.replace("Pegasos", "")
            tmp = tmp.replace("strat_", "")
            tmp = tmp.replace("_modified", "")
            tmp = tmp.replace(".sdf", "")
            tmp = tmp.replace("ache", "AChE")
            tmp = tmp.replace("ar", "AR")
            tmp = tmp.replace("cox2", "COX-2")
            tmp = tmp.replace("pdgfrb", "PDGFrb")
            tmp = tmp.replace("inha", "InhA")
            tmp = tmp.replace("src", "SRC")
            tmp = tmp.replace("p38", "P38 MAP")
            tmp = tmp.replace("fgfr1", "FGFr1")

            modified_data = [int(x) for x in splitted[1:] if x.strip().isdigit()]
            modifiedPegasosDict[tmp] = modified_data
            modifiedPegasos_labelArray.append(tmp)
            modifiedPegasos_dataArray.append(modified_data)

        if "method_pegasos" in line:
            splitted = line.strip().split(",")
            tmp = splitted[0]
            tmp = tmp.replace("_descriptor_MorganFingerprint4", "")
            tmp = tmp.replace("_method", "")
            tmp = tmp.replace("_pegasos", "")
            tmp = tmp.replace("Pegasos", "")
            tmp = tmp.replace("strat_", "")
            tmp = tmp.replace("_modified", "")
            tmp = tmp.replace(".sdf", "")
            tmp = tmp.replace("ache", "AChE")
            tmp = tmp.replace("ar", "AR")
            tmp = tmp.replace("cox2", "COX-2")
            tmp = tmp.replace("pdgfrb", "PDGFrb")
            tmp = tmp.replace("inha", "InhA")
            tmp = tmp.replace("src", "SRC")
            tmp = tmp.replace("p38", "P38 MAP")
            tmp = tmp.replace("fgfr1", "FGFr1")

            normal_data = [int(x) for x in splitted[1:] if x.strip().isdigit()]
            normalPegasosDict[tmp] = normal_data
            normalPegasos_labelArray.append(tmp)
            normalPegasos_dataArray.append(normal_data)

labels = list(modifiedPegasosDict.keys())
squashedLabels = []
indexToSplit = []
currentIndex = -1
for index, label in enumerate(labels):
    squashedLabels.append(label.split("_")[0])
    if currentIndex != label.split("_")[1]:
        indexToSplit.append(index)
        currentIndex = label.split("_")[1]

indexToSplit.append(len(labels))

values1 = [np.mean(val[0]) for val in modifiedPegasosDict.values()]
values2 = [np.mean(val[0]) for val in normalPegasosDict.values()]

plt.figure(figsize=(12.8, 7.2))
plt.rc ('font', size = 30)
plt.rc ('axes', titlesize = 30)
plt.rc ('axes', labelsize = 30)
plt.rc ('xtick', labelsize = 26)
plt.rc ('ytick', labelsize = 26)
plt.rc ('legend', fontsize = 30)

for i in range(len(indexToSplit)-1):
    current_values1 = values1[indexToSplit[i]:indexToSplit[i+1]]
    current_values2 = values2[indexToSplit[i]:indexToSplit[i+1]]

    current_labels = squashedLabels[indexToSplit[i]:indexToSplit[i+1]]
    #sorted order method zero is  All Constraints Learning Strategy
    if i == 0:
        learning_method = "All Constraints Learning Strategy"
    elif i == 1:
        learning_method = "Single Constraint Learning Strategy"
    else:
        learning_method = i
    bar_width = 0.35

    fig, ax = plt.subplots()
    x = np.arange(len(current_labels))

    ax.bar(x - bar_width/2, current_values1, width=bar_width, label='modified Pegasos', color='b')
    ax.bar(x + bar_width/2, current_values2, width=bar_width, label='Pegasos', color='r')


    fig.canvas.draw()
    y_max_display = ax.transData.transform((0, max(max(current_values1), max(current_values2))))
    y_max_axes = ax.transAxes.inverted().transform(y_max_display)[1]

    h   = 0.04
    gap = 0.06

    modified_values = list(modifiedPegasosDict.items())[indexToSplit[i]:indexToSplit[i+1]]
    normal_values = list(normalPegasosDict.items())[indexToSplit[i]:indexToSplit[i+1]]

    for j, ((key_mod, modified), (key_norm, normal)) in enumerate(zip(modified_values, normal_values)):
        t_stat, p_value = stats.ttest_rel(modified, normal, nan_policy='raise', alternative='two-sided')
        print(f"{current_labels[j]} t-Statistik: {t_stat:.4e}     p-Wert:      {p_value:.4e}")
        add_significance_bracket(ax, j-0.25, j+0.1, y_max_axes + gap*(j+0.5) + h, h, p_value)


    ax.set_xlabel(f'Data set')
    ax.set_ylabel('Number of update steps')
    ax.set_xticks(x, current_labels)
    ax.legend()
    fig.set_size_inches(18.5, 10.5)
    plt.savefig(f'{output}normal_vs_modified_pegasos_learningMethod_{learning_method}_full.jpg', bbox_inches='tight', dpi=600)
