import matplotlib.pyplot as plt
from collections import defaultdict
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

with open(f'{output}'"result.csv", "r") as f:
    for line in f:
        if "difference" in line:
            data = []
            splitted = line.split(",")
            for index, val in enumerate(splitted):
                if index == 0:
                    tmp = val.replace("_descriptor_MorganFingerprint4", "")
                    tmp = tmp.replace("_method", "")
                    tmp = tmp.replace("_pegasos", "")
                    tmp = tmp.replace("Pegasos", "")
                    tmp = tmp.replace("strat_", "")
                    tmp = tmp.replace("modified", "mod")
                    tmp = tmp.replace(".sdf", "")
                    labelArray.append(tmp)
                elif index == 1:
                    continue
                else:
                    data.append(int(val.strip()))
            dataArray.append(data)

        if "manual" and not "difference" in line:
            manual_data = []
            splitted = line.split(",")
            for index, val in enumerate(splitted):
                if index == 0:
                    tmp = val.replace("_descriptor_MorganFingerprint4", "")
                    tmp = tmp.replace("_method", "")
                    tmp = tmp.replace("_pegasos", "")
                    tmp = tmp.replace("Pegasos", "")
                    tmp = tmp.replace("strat_", "")
                    tmp = tmp.replace("modified", "mod")
                    tmp = tmp.replace(".sdf", "")
                    manual_labelArray.append(tmp)
                elif index == 1:
                    continue
                else:
                    manual_data.append(int(val.strip()))
            manual_dataArray.append(manual_data)

        if "ml" and not "difference" in line:
            ml_data = []
            splitted = line.split(",")
            for index, val in enumerate(splitted):
                if index == 0:
                    tmp = val.replace("_descriptor_MorganFingerprint4", "")
                    tmp = tmp.replace("_method", "")
                    tmp = tmp.replace("_pegasos", "")
                    tmp = tmp.replace("Pegasos", "")
                    tmp = tmp.replace("strat_", "")
                    tmp = tmp.replace("modified", "mod")
                    tmp = tmp.replace(".sdf", "")
                    ml_labelArray.append(tmp)
                elif index == 1:
                    continue
                else:
                    ml_data.append(int(val.strip()))
            ml_dataArray.append(ml_data)

        if ("manual" or "ml") and not "difference" in line:
            if not "strat_0" in line:
                manual_ml_data = []
                splitted = line.split(",")
                for index, val in enumerate(splitted):
                    if index == 0:
                        splittedCol = val.split("_")
                        tmp = ""
                        for index, val in enumerate(splittedCol):
                            if index == 0:
                                tmp = val.replace(".sdf", "")
                            if index == 2:
                                if val != "0":
                                  tmp += "_" + val
                            if index == 4:
                               tmp += "_" + val
                    elif index == 1:
                        if "ml" in val:
                            tmp += "_" + val
                        elif "manual" in val:
                            tmp += "_" + val

                    else:
                        manual_ml_data.append(int(val.strip()))

                manual_ml_labelArray.append(tmp)
                manual_ml_dataArray.append(manual_ml_data)

to_remove = []
helperSet = {}
for index, val in enumerate(manual_ml_labelArray):
    if "manual" in val:
        splitted = val.split("_")
        if helperSet.get(splitted[0]) == None:
            helperSet[splitted[0]] = splitted[0]
        else:
            to_remove.append(index)

for index in reversed(to_remove):
    manual_ml_labelArray.pop(index)
    manual_ml_dataArray.pop(index)

multi_dict = defaultdict(list)
for index, val in enumerate(manual_ml_labelArray):
    splitted = val.split("_")
    if splitted[3] != "manual":
        label = splitted[2]
    else:
       label = splitted[3]
    multi_dict[splitted[0]].append((label, manual_ml_dataArray[index]))

plt.rc ('font', size = 20)
plt.rc ('axes', titlesize = 20)
plt.rc ('axes', labelsize = 20)
plt.rc ('xtick', labelsize = 20)
plt.rc ('ytick', labelsize = 20)
plt.rc ('legend', fontsize = 20)

for k,v in multi_dict.items():
    fig2 = plt.figure(figsize =(12.8, 7.2))
    plot_data = []
    plot_label = []
    for tuple in v:
        tmp = tuple[0]
        tmp = tmp.replace("manual", "Manual")
        tmp = tmp.replace("modifiedPegasos", "modified Pegasos")
        tmp = tmp.replace("pegasos", "Pegasos")
        plot_label.append(tmp)
        plot_data.append(tuple[1])

    ax  = fig2.add_subplot(111)
    bp = ax.boxplot(plot_data,notch=1,showmeans=True,patch_artist=True)

    fig2.canvas.draw()
    y_max_display = ax.transData.transform((0, max(max(g) for g in plot_data)))
    y_max_axes = ax.transAxes.inverted().transform(y_max_display)[1]

    h   = 0.04
    gap = 0.08

    assert plot_label[0] == 'Manual'
    for i, data in enumerate(plot_data[1:]):
        t_stat, p_value = stats.ttest_rel(plot_data[0], data, nan_policy='raise', alternative='two-sided')
        print(f"{plot_label[i+1]} t-Statistik: {t_stat:.4e}     p-Wert:      {p_value:.4e}")
        add_significance_bracket(ax, 1, i+2, y_max_axes + gap*(i+1) + h, h, p_value)

    ax.set_xticklabels(plot_label)
    ax.tick_params(axis='x',labelrotation=90)

    colors = ['pink', 'lightblue', 'lightgreen', 'lightblue', 'lightgreen']
    patches = []
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patches.append(patch)

    fig2.legend(patches, ['Manual', 'All Constraints Learning Strategy', 'Single Constraint Learning Strategy'], loc='lower left')
    ax.yaxis.grid(True)
    ax.set_xlabel('      Method')
    ax.set_ylabel('number of user modifications')

    plt.savefig(f'{output}learningResult_{k}.jpg', bbox_inches='tight', dpi=600)
