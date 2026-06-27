#include "mainwindow.h"

#include <QAction>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMenuBar>
#include <QMessageBox>
#include <QPainter>
#include <QPen>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QSqlError>
#include <QSqlQuery>
#include <QStatusBar>
#include <QTextCursor>
#include <QTextStream>
#include <QToolBar>
#include <QUrl>
#include <QVBoxLayout>

namespace {

QStringList imageNameFilters() {
    return {"*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"};
}

QString formatMetric(double value) {
    return value < 0.0 ? "-" : QString::number(value, 'f', 4);
}

QStringList parseNamesInline(const QString &text) {
    QString value = text.trimmed();
    if (value.startsWith('[') && value.endsWith(']')) {
        value = value.mid(1, value.size() - 2);
    }

    QStringList names;
    const QStringList rawParts = value.split(',', Qt::SkipEmptyParts);
    for (QString part : rawParts) {
        part = part.trimmed();
        if ((part.startsWith('"') && part.endsWith('"')) || (part.startsWith('\'') && part.endsWith('\''))) {
            part = part.mid(1, part.size() - 2);
        }
        if (!part.isEmpty()) {
            names << part;
        }
    }
    return names;
}

bool sameBoxes(const QList<BoundingBox> &left, const QList<BoundingBox> &right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (int index = 0; index < left.size(); ++index) {
        if (left.at(index).classId != right.at(index).classId || left.at(index).rect != right.at(index).rect) {
            return false;
        }
    }
    return true;
}

} // namespace

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent) {
    setWindowTitle("烟头检测模型");
    resize(1460, 940);

    trainProcess = new QProcess(this);
    connect(trainProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readTrainLogs);
    connect(trainProcess, &QProcess::readyReadStandardError, this, &MainWindow::readTrainLogs);
    connect(trainProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onTrainFinished);

    quantizeProcess = new QProcess(this);
    connect(quantizeProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readQuantizeLogs);
    connect(quantizeProcess, &QProcess::readyReadStandardError, this, &MainWindow::readQuantizeLogs);
    connect(quantizeProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onQuantizeFinished);

    inferProcess = new QProcess(this);
    connect(inferProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readInferLogs);
    connect(inferProcess, &QProcess::readyReadStandardError, this, &MainWindow::readInferLogs);
    connect(inferProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onInferenceFinished);

    setupUI();
    setupMenusAndToolbars();
    initDatabase();
    loadDefaults();
    showStatusMessage("Qt/C++ 工作站已就绪，可直接在 Qt Creator 中运行。");
}

MainWindow::~MainWindow() {
    if (trainProcess->state() == QProcess::Running) {
        trainProcess->kill();
    }
    if (quantizeProcess->state() == QProcess::Running) {
        quantizeProcess->kill();
    }
    if (inferProcess->state() == QProcess::Running) {
        inferProcess->kill();
    }
    if (database.isOpen()) {
        database.close();
    }
}

void MainWindow::setupUI() {
    tabWidget = new QTabWidget(this);
    tabWidget->setDocumentMode(true);
    setCentralWidget(tabWidget);

    QWidget *tab1 = new QWidget();
    QWidget *tab2 = new QWidget();
    QWidget *tab3 = new QWidget();
    QWidget *tab4 = new QWidget();

    tabWidget->addTab(tab1, "1. 标注工具");
    tabWidget->addTab(tab2, "2. 训练");
    tabWidget->addTab(tab3, "3. 模型量化");
    tabWidget->addTab(tab4, "4. 图像分析");

    setupAnnotationTab(tab1);
    setupTrainingTab(tab2);
    setupQuantizeTab(tab3);
    setupAnalysisTab(tab4);

    statusBar()->showMessage("欢迎使用烟头识别桌面系统。", 4000);
}

void MainWindow::setupMenusAndToolbars() {
    QMenu *fileMenu = menuBar()->addMenu("文件");
    QAction *openWorkspaceAction = fileMenu->addAction("打开 YOLO 工作目录");
    QAction *openDatasetAction = fileMenu->addAction("选择数据集 YAML");
    QAction *openImageDirAction = fileMenu->addAction("选择图片目录");
    QAction *openLabelDirAction = fileMenu->addAction("选择标签目录");
    fileMenu->addSeparator();
    QAction *exitAction = fileMenu->addAction("退出");

    QMenu *toolMenu = menuBar()->addMenu("工具");
    QAction *refreshHistoriesAction = toolMenu->addAction("刷新数据库记录");
    QAction *openExplorerAction = toolMenu->addAction("打开 YOLO 工作目录");

    QMenu *helpMenu = menuBar()->addMenu("帮助");
    QAction *aboutAction = helpMenu->addAction("关于");

    connect(openWorkspaceAction, &QAction::triggered, this, &MainWindow::onSelectWorkspaceClicked);
    connect(openDatasetAction, &QAction::triggered, this, &MainWindow::onSelectYamlClicked);
    connect(openImageDirAction, &QAction::triggered, this, &MainWindow::onOpenFolderClicked);
    connect(openLabelDirAction, &QAction::triggered, this, &MainWindow::onSelectLabelDirClicked);
    connect(refreshHistoriesAction, &QAction::triggered, this, [this]() {
        refreshTrainingHistory();
        refreshInferenceHistory();
        showStatusMessage("数据库记录已刷新。");
    });
    connect(openExplorerAction, &QAction::triggered, this, &MainWindow::openWorkspaceInExplorer);
    connect(exitAction, &QAction::triggered, this, &QWidget::close);
    connect(aboutAction, &QAction::triggered, this, [this]() {
        QMessageBox::information(
            this,
            "关于",
            "烟头识别智能工作站 V2.0\n\n"
            "当前版本基于 Qt Widgets + C++ + QProcess 实现，集成了标注、训练、量化和推理演示流程。"
            );
    });

    QToolBar *toolBar = addToolBar("快捷工具");
    toolBar->setMovable(false);
    toolBar->addAction(openDatasetAction);
    toolBar->addAction(openImageDirAction);
    toolBar->addAction(openLabelDirAction);
    toolBar->addSeparator();
    toolBar->addAction(refreshHistoriesAction);
    toolBar->addAction(openExplorerAction);
}

void MainWindow::setupAnnotationTab(QWidget *tab) {
    auto *mainLayout = new QHBoxLayout(tab);
    auto *leftCard = new QGroupBox("数据集与图像列表");
    auto *centerCard = new QGroupBox("矩形框标注区");
    auto *rightCard = new QGroupBox("类别与标注信息");

    leftCard->setMinimumWidth(320);
    rightCard->setMinimumWidth(360);

    auto *leftLayout = new QVBoxLayout(leftCard);
    auto *yamlRow = new QHBoxLayout();
    annotationYamlEdit = new QLineEdit();
    auto *yamlBtn = new QPushButton("YAML...");
    connect(yamlBtn, &QPushButton::clicked, this, &MainWindow::onSelectYamlClicked);
    yamlRow->addWidget(new QLabel("数据集:"));
    yamlRow->addWidget(annotationYamlEdit);
    yamlRow->addWidget(yamlBtn);
    leftLayout->addLayout(yamlRow);

    auto *imgRow = new QHBoxLayout();
    annotationImageDirEdit = new QLineEdit();
    auto *imgBtn = new QPushButton("图片目录");
    connect(imgBtn, &QPushButton::clicked, this, &MainWindow::onOpenFolderClicked);
    imgRow->addWidget(new QLabel("图片:"));
    imgRow->addWidget(annotationImageDirEdit);
    imgRow->addWidget(imgBtn);
    leftLayout->addLayout(imgRow);

    auto *labelRow = new QHBoxLayout();
    annotationLabelDirEdit = new QLineEdit();
    auto *labelBtn = new QPushButton("标签目录");
    connect(labelBtn, &QPushButton::clicked, this, &MainWindow::onSelectLabelDirClicked);
    labelRow->addWidget(new QLabel("标签:"));
    labelRow->addWidget(annotationLabelDirEdit);
    labelRow->addWidget(labelBtn);
    leftLayout->addLayout(labelRow);

    annotationStatsLabel = new QLabel();
    annotationStatsLabel->setWordWrap(true);
    annotationStatsLabel->setStyleSheet("background:#f8fafc;border:1px solid #dbeafe;border-radius:8px;padding:8px;color:#334155;");
    leftLayout->addWidget(annotationStatsLabel);

    imageListWidget = new QListWidget();
    imageListWidget->setStyleSheet("QListWidget{background:white;border:1px solid #d4dbe7;border-radius:8px;}");
    connect(imageListWidget, &QListWidget::itemClicked, this, &MainWindow::onImageSelected);
    leftLayout->addWidget(new QLabel("图像列表:"));
    leftLayout->addWidget(imageListWidget, 1);

    auto *centerLayout = new QVBoxLayout(centerCard);
    auto *canvasHint = new QLabel("左键新建框，拖动已有框可移动；右侧支持删除、改类别、编辑坐标以及撤销/重做。");
    canvasHint->setStyleSheet("color:#475569;");
    centerLayout->addWidget(canvasHint);
    auto *scrollArea = new QScrollArea();
    scrollArea->setWidgetResizable(true);
    scrollArea->setAlignment(Qt::AlignCenter);
    drawLabel = new DrawLabel();
    connect(drawLabel, &DrawLabel::boxDrawn, this, &MainWindow::onBoxDrawn);
    connect(drawLabel, &DrawLabel::boxesChanged, this, &MainWindow::onAnnotationBoxesChanged);
    connect(drawLabel, &DrawLabel::selectedBoxChanged, this, &MainWindow::onAnnotationSelectionChanged);
    scrollArea->setWidget(drawLabel);
    centerLayout->addWidget(scrollArea, 1);

    auto *saveRow = new QHBoxLayout();
    annotationUndoBtn = new QPushButton("撤销");
    annotationRedoBtn = new QPushButton("重做");
    auto *saveBtn = new QPushButton("保存 YOLO 标签");
    annotationUndoBtn->setEnabled(false);
    annotationRedoBtn->setEnabled(false);
    annotationUndoBtn->setStyleSheet("background:#e2e8f0;padding:8px 16px;border-radius:8px;");
    annotationRedoBtn->setStyleSheet("background:#e2e8f0;padding:8px 16px;border-radius:8px;");
    saveBtn->setStyleSheet("background:#1d4ed8;color:white;font-weight:bold;padding:8px 16px;border-radius:8px;");
    connect(annotationUndoBtn, &QPushButton::clicked, this, &MainWindow::onUndoAnnotationClicked);
    connect(annotationRedoBtn, &QPushButton::clicked, this, &MainWindow::onRedoAnnotationClicked);
    connect(saveBtn, &QPushButton::clicked, this, &MainWindow::onSaveAnnotationClicked);
    saveRow->addWidget(annotationUndoBtn);
    saveRow->addWidget(annotationRedoBtn);
    saveRow->addStretch();
    saveRow->addWidget(saveBtn);
    centerLayout->addLayout(saveRow);

    auto *rightLayout = new QVBoxLayout(rightCard);
    classComboBox = new QComboBox();
    connect(classComboBox, QOverload<int>::of(&QComboBox::currentIndexChanged), [this](int index) {
        drawLabel->currentClassId = index;
    });
    rightLayout->addWidget(new QLabel("当前类别:"));
    rightLayout->addWidget(classComboBox);

    auto *classBtnRow = new QHBoxLayout();
    auto *addClassBtn = new QPushButton("新增类别");
    auto *deleteClassBtn = new QPushButton("删除类别");
    connect(addClassBtn, &QPushButton::clicked, this, &MainWindow::onAddClassClicked);
    connect(deleteClassBtn, &QPushButton::clicked, this, &MainWindow::onDeleteClassClicked);
    classBtnRow->addWidget(addClassBtn);
    classBtnRow->addWidget(deleteClassBtn);
    rightLayout->addLayout(classBtnRow);

    rightLayout->addWidget(new QLabel("当前图像标注列表:"));
    boxListWidget = new QListWidget();
    boxListWidget->setStyleSheet("QListWidget{background:white;border:1px solid #d4dbe7;border-radius:8px;}");
    connect(boxListWidget, &QListWidget::itemSelectionChanged, this, &MainWindow::onBoxListSelectionChanged);
    rightLayout->addWidget(boxListWidget, 1);

    auto *editorGroup = new QGroupBox("标注框编辑");
    auto *editorLayout = new QFormLayout(editorGroup);
    boxXSpin = new QSpinBox();
    boxYSpin = new QSpinBox();
    boxWSpin = new QSpinBox();
    boxHSpin = new QSpinBox();
    for (QSpinBox *spin : {boxXSpin, boxYSpin, boxWSpin, boxHSpin}) {
        spin->setRange(0, 10000);
    }
    boxWSpin->setMinimum(1);
    boxHSpin->setMinimum(1);

    auto *xyRow = new QHBoxLayout();
    xyRow->addWidget(new QLabel("X"));
    xyRow->addWidget(boxXSpin);
    xyRow->addWidget(new QLabel("Y"));
    xyRow->addWidget(boxYSpin);
    auto *xyWidget = new QWidget();
    xyWidget->setLayout(xyRow);
    editorLayout->addRow("位置:", xyWidget);

    auto *whRow = new QHBoxLayout();
    whRow->addWidget(new QLabel("W"));
    whRow->addWidget(boxWSpin);
    whRow->addWidget(new QLabel("H"));
    whRow->addWidget(boxHSpin);
    auto *whWidget = new QWidget();
    whWidget->setLayout(whRow);
    editorLayout->addRow("尺寸:", whWidget);

    auto *applyBoxBtn = new QPushButton("应用坐标");
    connect(applyBoxBtn, &QPushButton::clicked, this, &MainWindow::onApplyBoxGeometryClicked);
    editorLayout->addRow(applyBoxBtn);
    rightLayout->addWidget(editorGroup);

    auto *boxBtnRow = new QHBoxLayout();
    auto *deleteBoxBtn = new QPushButton("删除选中框");
    auto *changeClassBtn = new QPushButton("改为当前类别");
    connect(deleteBoxBtn, &QPushButton::clicked, this, &MainWindow::onDeleteSelectedBoxClicked);
    connect(changeClassBtn, &QPushButton::clicked, this, &MainWindow::onApplyCurrentClassToSelectedBox);
    boxBtnRow->addWidget(deleteBoxBtn);
    boxBtnRow->addWidget(changeClassBtn);
    rightLayout->addLayout(boxBtnRow);

    mainLayout->addWidget(leftCard, 2);
    mainLayout->addWidget(centerCard, 6);
    mainLayout->addWidget(rightCard, 3);
}

void MainWindow::setupTrainingTab(QWidget *tab) {
    auto *mainLayout = new QHBoxLayout(tab);
    auto *leftCard = new QGroupBox("训练参数设置");
    auto *rightCard = new QGroupBox("训练过程与结果");
    leftCard->setMinimumWidth(470);

    auto *leftLayout = new QVBoxLayout(leftCard);

    auto *workspaceGroup = new QGroupBox("全局环境");
    auto *workspaceForm = new QFormLayout(workspaceGroup);
    workspaceRootEdit = new QLineEdit();
    auto *workspaceBtn = new QPushButton("工作目录...");
    connect(workspaceBtn, &QPushButton::clicked, this, &MainWindow::onSelectWorkspaceClicked);
    auto *workspaceRow = new QHBoxLayout();
    workspaceRow->addWidget(workspaceRootEdit);
    workspaceRow->addWidget(workspaceBtn);
    auto *workspaceRowWidget = new QWidget();
    workspaceRowWidget->setLayout(workspaceRow);
    workspaceForm->addRow("YOLO 根目录:", workspaceRowWidget);

    pythonPathEdit = new QLineEdit();
    auto *pythonBtn = new QPushButton("Python...");
    connect(pythonBtn, &QPushButton::clicked, this, &MainWindow::onSelectPythonClicked);
    auto *pythonRow = new QHBoxLayout();
    pythonRow->addWidget(pythonPathEdit);
    pythonRow->addWidget(pythonBtn);
    auto *pythonRowWidget = new QWidget();
    pythonRowWidget->setLayout(pythonRow);
    workspaceForm->addRow("解释器:", pythonRowWidget);
    leftLayout->addWidget(workspaceGroup);

    auto *datasetGroup = new QGroupBox("数据集设置");
    auto *datasetForm = new QFormLayout(datasetGroup);
    datasetPathEdit = new QLineEdit();
    auto *datasetBtn = new QPushButton("数据集...");
    connect(datasetBtn, &QPushButton::clicked, this, &MainWindow::onSelectDatasetClicked);
    auto *datasetRow = new QHBoxLayout();
    datasetRow->addWidget(datasetPathEdit);
    datasetRow->addWidget(datasetBtn);
    auto *datasetRowWidget = new QWidget();
    datasetRowWidget->setLayout(datasetRow);
    datasetForm->addRow("数据集 YAML:", datasetRowWidget);

    trainSetEdit = new QLineEdit();
    auto *trainSetBtn = new QPushButton("训练集...");
    connect(trainSetBtn, &QPushButton::clicked, this, &MainWindow::onSelectTrainSetClicked);
    auto *trainSetRow = new QHBoxLayout();
    trainSetRow->addWidget(trainSetEdit);
    trainSetRow->addWidget(trainSetBtn);
    auto *trainSetRowWidget = new QWidget();
    trainSetRowWidget->setLayout(trainSetRow);
    datasetForm->addRow("训练集:", trainSetRowWidget);

    valSetEdit = new QLineEdit();
    auto *valSetBtn = new QPushButton("验证集...");
    connect(valSetBtn, &QPushButton::clicked, this, &MainWindow::onSelectValSetClicked);
    auto *valSetRow = new QHBoxLayout();
    valSetRow->addWidget(valSetEdit);
    valSetRow->addWidget(valSetBtn);
    auto *valSetRowWidget = new QWidget();
    valSetRowWidget->setLayout(valSetRow);
    datasetForm->addRow("验证集:", valSetRowWidget);

    leftLayout->addWidget(datasetGroup);

    auto *paramGroup = new QGroupBox("超参数设置");
    auto *paramForm = new QFormLayout(paramGroup);

    epochSpin = new QSpinBox();
    epochSpin->setRange(1, 500);
    epochSpin->setValue(30);
    batchSpin = new QSpinBox();
    batchSpin->setRange(1, 128);
    batchSpin->setValue(4);

    auto *firstRow = new QHBoxLayout();
    firstRow->addWidget(new QLabel("Epoch"));
    firstRow->addWidget(epochSpin);
    firstRow->addSpacing(12);
    firstRow->addWidget(new QLabel("Batch Size"));
    firstRow->addWidget(batchSpin);
    auto *firstRowWidget = new QWidget();
    firstRowWidget->setLayout(firstRow);
    paramForm->addRow("基础参数:", firstRowWidget);

    lrSpin = new QDoubleSpinBox();
    lrSpin->setDecimals(4);
    lrSpin->setRange(0.0001, 1.0);
    lrSpin->setSingleStep(0.0010);
    lrSpin->setValue(0.0100);

    auto *secondRow = new QHBoxLayout();
    secondRow->addWidget(new QLabel("学习率"));
    secondRow->addWidget(lrSpin);
    secondRow->addStretch();
    auto *secondRowWidget = new QWidget();
    secondRowWidget->setLayout(secondRow);
    paramForm->addRow("学习率:", secondRowWidget);

    startTrainBtn = new QPushButton("开始训练");
    startTrainBtn->setStyleSheet("background:#16a34a;color:white;font-weight:bold;padding:10px;border-radius:8px;");
    connect(startTrainBtn, &QPushButton::clicked, this, &MainWindow::onStartTrainingClicked);
    paramForm->addRow(startTrainBtn);
    leftLayout->addWidget(paramGroup);

    auto *rightLayout = new QVBoxLayout(rightCard);
    auto *progressGroup = new QGroupBox("训练过程");
    auto *progressLayout = new QVBoxLayout(progressGroup);
    trainProgressBar = new QProgressBar();
    trainProgressBar->setRange(0, 100);
    trainProgressBar->setValue(0);
    trainProgressLabel = new QLabel("等待启动训练");
    trainProgressLabel->setWordWrap(true);
    progressLayout->addWidget(trainProgressBar);
    progressLayout->addWidget(trainProgressLabel);
    rightLayout->addWidget(progressGroup);

    trainLogEdit = new QTextEdit();
    trainLogEdit->setReadOnly(true);
    trainLogEdit->setStyleSheet("background:#0f172a;color:#e2e8f0;font-family:Consolas;border-radius:8px;");
    rightLayout->addWidget(new QLabel("训练实时日志:"));
    rightLayout->addWidget(trainLogEdit, 2);

    auto *metricGroup = new QGroupBox("训练结果摘要");
    auto *metricForm = new QFormLayout(metricGroup);
    accuracyValueLabel = new QLabel("-");
    recallValueLabel = new QLabel("-");
    bestModelLabel = new QLabel("最佳模型: -");
    bestModelLabel->setWordWrap(true);
    metricForm->addRow("准确率 Accuracy/Precision:", accuracyValueLabel);
    metricForm->addRow("召回率 Recall:", recallValueLabel);
    metricForm->addRow(bestModelLabel);
    rightLayout->addWidget(metricGroup);

    auto *plotGroup = new QGroupBox("训练指标可视化 Accuracy / Recall");
    auto *plotLayout = new QVBoxLayout(plotGroup);
    auto *plotScroll = new QScrollArea();
    plotScroll->setWidgetResizable(true);
    trainPlotLabel = new QLabel("训练完成后将自动显示 Accuracy 与 Recall 曲线");
    trainPlotLabel->setAlignment(Qt::AlignCenter);
    trainPlotLabel->setStyleSheet("background:#111827;color:#94a3b8;padding:12px;border:1px dashed #475569;");
    plotScroll->setWidget(trainPlotLabel);
    plotLayout->addWidget(plotScroll);
    rightLayout->addWidget(plotGroup, 2);

    auto *historyGroup = new QGroupBox("训练结果数据库记录");
    auto *historyLayout = new QVBoxLayout(historyGroup);
    trainHistoryTable = new QTableWidget(0, 5);
    trainHistoryTable->setHorizontalHeaderLabels({"名称", "状态", "Accuracy", "Recall", "完成时间"});
    trainHistoryTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    trainHistoryTable->verticalHeader()->setVisible(false);
    trainHistoryTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    trainHistoryTable->setSelectionMode(QAbstractItemView::NoSelection);
    historyLayout->addWidget(trainHistoryTable);
    rightLayout->addWidget(historyGroup, 1);

    mainLayout->addWidget(leftCard, 3);
    mainLayout->addWidget(rightCard, 5);
}

void MainWindow::setupQuantizeTab(QWidget *tab) {
    auto *mainLayout = new QVBoxLayout(tab);

    auto *configGroup = new QGroupBox("量化与导出设置");
    auto *configForm = new QFormLayout(configGroup);
    quantTypeComboBox = new QComboBox();
    quantTypeComboBox->addItems({"训练后量化（PTQ）", "量化感知训练（QAT，界面预留）"});
    configForm->addRow("量化类型:", quantTypeComboBox);

    quantRouteComboBox = new QComboBox();
    quantRouteComboBox->addItems({"PyTorch 半精度（FP16）", "ONNX 部署模型导出"});
    configForm->addRow("量化途径:", quantRouteComboBox);

    quantModelEdit = new QLineEdit();
    auto *modelBtn = new QPushButton("模型...");
    connect(modelBtn, &QPushButton::clicked, this, &MainWindow::onSelectQuantModelClicked);
    auto *modelRow = new QHBoxLayout();
    modelRow->addWidget(quantModelEdit);
    modelRow->addWidget(modelBtn);
    auto *modelRowWidget = new QWidget();
    modelRowWidget->setLayout(modelRow);
    configForm->addRow("待量化模型:", modelRowWidget);

    auto *quantHint = new QLabel("本页只负责模型轻量化和部署格式导出；真正的图像推理请到“图像分析”页执行。");
    quantHint->setWordWrap(true);
    quantHint->setStyleSheet("color:#475569;");
    configForm->addRow(quantHint);

    auto *quantBtnRow = new QHBoxLayout();
    fp16Btn = new QPushButton("导出 FP16");
    fp16Btn->setStyleSheet("background:#7c3aed;color:white;font-weight:bold;padding:8px;border-radius:8px;");
    onnxBtn = new QPushButton("导出 ONNX");
    onnxBtn->setStyleSheet("background:#2563eb;color:white;font-weight:bold;padding:8px;border-radius:8px;");
    connect(fp16Btn, &QPushButton::clicked, this, &MainWindow::onStartFp16Clicked);
    connect(onnxBtn, &QPushButton::clicked, this, &MainWindow::onStartOnnxClicked);
    quantBtnRow->addWidget(fp16Btn);
    quantBtnRow->addWidget(onnxBtn);
    configForm->addRow(quantBtnRow);
    mainLayout->addWidget(configGroup);

    auto *logGroup = new QGroupBox("量化日志");
    auto *logLayout = new QVBoxLayout(logGroup);
    quantizeLogEdit = new QTextEdit();
    quantizeLogEdit->setReadOnly(true);
    quantizeLogEdit->setStyleSheet("background:#111827;color:#e2e8f0;font-family:Consolas;border-radius:8px;");
    logLayout->addWidget(quantizeLogEdit);
    mainLayout->addWidget(logGroup, 1);
}

void MainWindow::setupAnalysisTab(QWidget *tab) {
    auto *mainLayout = new QVBoxLayout(tab);

    auto *paramGroup = new QGroupBox("图像分析参数");
    auto *paramForm = new QFormLayout(paramGroup);
    analysisModeComboBox = new QComboBox();
    analysisModeComboBox->addItems({
        "使用训练后 PT 模型进行推理（量化前）",
        "使用量化后 FP16 模型进行推理",
        "使用量化后 ONNX 模型进行推理"
    });
    connect(analysisModeComboBox, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &MainWindow::onInferenceModeChanged);
    paramForm->addRow("推理方式:", analysisModeComboBox);

    analysisModelEdit = new QLineEdit();
    auto *analysisModelBtn = new QPushButton("模型...");
    connect(analysisModelBtn, &QPushButton::clicked, this, &MainWindow::onSelectAnalysisModelClicked);
    auto *analysisModelRow = new QHBoxLayout();
    analysisModelRow->addWidget(analysisModelEdit);
    analysisModelRow->addWidget(analysisModelBtn);
    auto *analysisModelWidget = new QWidget();
    analysisModelWidget->setLayout(analysisModelRow);
    paramForm->addRow("推理模型:", analysisModelWidget);

    testImageEdit = new QLineEdit();
    auto *imageBtn = new QPushButton("图片...");
    auto *folderBtn = new QPushButton("文件夹...");
    connect(imageBtn, &QPushButton::clicked, this, &MainWindow::onSelectTestImageClicked);
    connect(folderBtn, &QPushButton::clicked, this, &MainWindow::onSelectTestFolderClicked);
    auto *imageRow = new QHBoxLayout();
    imageRow->addWidget(testImageEdit);
    imageRow->addWidget(imageBtn);
    imageRow->addWidget(folderBtn);
    auto *imageWidget = new QWidget();
    imageWidget->setLayout(imageRow);
    paramForm->addRow("待检测图片/文件夹:", imageWidget);

    auto *analysisHint = new QLabel("可选择单张图片，也可以选择整个文件夹批量推理；批量完成后用“上一张/下一张”查看每张检测结果。");
    analysisHint->setWordWrap(true);
    analysisHint->setStyleSheet("color:#475569;");
    paramForm->addRow(analysisHint);

    inferBtn = new QPushButton("开始推理");
    inferBtn->setStyleSheet("background:#db2777;color:white;font-weight:bold;padding:10px;border-radius:8px;");
    connect(inferBtn, &QPushButton::clicked, this, &MainWindow::onStartInferenceClicked);
    paramForm->addRow(inferBtn);
    mainLayout->addWidget(paramGroup);

    auto *previewToolbar = new QHBoxLayout();
    auto *zoomInBtn = new QPushButton("放大");
    auto *zoomOutBtn = new QPushButton("缩小");
    auto *rotateLeftBtn = new QPushButton("左转");
    auto *rotateRightBtn = new QPushButton("右转");
    auto *resetBtn = new QPushButton("重置视图");
    prevInferenceBtn = new QPushButton("上一张");
    nextInferenceBtn = new QPushButton("下一张");
    inferenceIndexLabel = new QLabel("0 / 0");
    prevInferenceBtn->setEnabled(false);
    nextInferenceBtn->setEnabled(false);
    connect(zoomInBtn, &QPushButton::clicked, this, &MainWindow::zoomInferenceIn);
    connect(zoomOutBtn, &QPushButton::clicked, this, &MainWindow::zoomInferenceOut);
    connect(rotateLeftBtn, &QPushButton::clicked, this, &MainWindow::rotateInferenceLeft);
    connect(rotateRightBtn, &QPushButton::clicked, this, &MainWindow::rotateInferenceRight);
    connect(resetBtn, &QPushButton::clicked, this, &MainWindow::resetInferenceView);
    connect(prevInferenceBtn, &QPushButton::clicked, this, &MainWindow::showPreviousInferenceResult);
    connect(nextInferenceBtn, &QPushButton::clicked, this, &MainWindow::showNextInferenceResult);
    previewToolbar->addWidget(zoomInBtn);
    previewToolbar->addWidget(zoomOutBtn);
    previewToolbar->addWidget(rotateLeftBtn);
    previewToolbar->addWidget(rotateRightBtn);
    previewToolbar->addWidget(resetBtn);
    previewToolbar->addSpacing(18);
    previewToolbar->addWidget(prevInferenceBtn);
    previewToolbar->addWidget(nextInferenceBtn);
    previewToolbar->addWidget(inferenceIndexLabel);
    previewToolbar->addStretch();
    previewToolbar->addWidget(new QLabel("滚动条支持平移查看大图。"));
    mainLayout->addLayout(previewToolbar);

    auto *previewLayout = new QHBoxLayout();
    auto *sourceGroup = new QGroupBox("原图预览");
    auto *sourceLayout = new QVBoxLayout(sourceGroup);
    sourceImageScrollArea = new QScrollArea();
    sourceImageScrollArea->setWidgetResizable(false);
    sourceImageLabel = new QLabel("选择图片后在此显示原图");
    sourceImageLabel->setAlignment(Qt::AlignCenter);
    sourceImageLabel->setStyleSheet("background:#111827;color:#94a3b8;border:2px dashed #475569;min-width:520px;min-height:360px;");
    sourceImageScrollArea->setWidget(sourceImageLabel);
    sourceLayout->addWidget(sourceImageScrollArea);

    auto *resultGroup = new QGroupBox("推理结果预览");
    auto *resultLayout = new QVBoxLayout(resultGroup);
    resultImageScrollArea = new QScrollArea();
    resultImageScrollArea->setWidgetResizable(false);
    resultImageLabel = new QLabel("点击开始推理后在此显示结果图");
    resultImageLabel->setAlignment(Qt::AlignCenter);
    resultImageLabel->setStyleSheet("background:#111827;color:#94a3b8;border:2px dashed #475569;min-width:520px;min-height:360px;");
    resultImageScrollArea->setWidget(resultImageLabel);
    resultLayout->addWidget(resultImageScrollArea);

    previewLayout->addWidget(sourceGroup, 1);
    previewLayout->addWidget(resultGroup, 1);
    mainLayout->addLayout(previewLayout, 2);

    auto *bottomLayout = new QHBoxLayout();
    auto *resultTableGroup = new QGroupBox("检测结果");
    auto *resultTableLayout = new QVBoxLayout(resultTableGroup);
    inferResultTable = new QTableWidget(0, 3);
    inferResultTable->setHorizontalHeaderLabels({"类别", "置信度", "框坐标"});
    inferResultTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    inferResultTable->verticalHeader()->setVisible(false);
    inferResultTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    resultTableLayout->addWidget(inferResultTable);

    inferLogEdit = new QTextEdit();
    inferLogEdit->setReadOnly(true);
    inferLogEdit->setMaximumHeight(120);
    inferLogEdit->setStyleSheet("background:#0f172a;color:#e2e8f0;font-family:Consolas;border-radius:8px;");
    resultTableLayout->addWidget(inferLogEdit);

    auto *historyGroup = new QGroupBox("推理结果数据库记录");
    auto *historyLayout = new QVBoxLayout(historyGroup);
    inferHistoryTable = new QTableWidget(0, 5);
    inferHistoryTable->setHorizontalHeaderLabels({"模型", "图片", "目标数", "耗时ms", "时间"});
    inferHistoryTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    inferHistoryTable->verticalHeader()->setVisible(false);
    inferHistoryTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    inferHistoryTable->setSelectionMode(QAbstractItemView::NoSelection);
    historyLayout->addWidget(inferHistoryTable);

    bottomLayout->addWidget(resultTableGroup, 3);
    bottomLayout->addWidget(historyGroup, 2);
    mainLayout->addLayout(bottomLayout, 1);
}

QString MainWindow::defaultWorkspaceRoot() const {
    const QString candidate = "C:/Users/lenovo/Desktop/Smoke-Detect-by-yolov5_v2/Smoke-Detect-by-yolov5_v2";
    return QDir(candidate).exists() ? candidate : QDir::homePath();
}

QString MainWindow::defaultPythonExecutable() const {
    const QString pytorchEnv = "D:/Anaconda3/envs/pytorch/python.exe";
    if (QFileInfo::exists(pytorchEnv)) {
        return pytorchEnv;
    }
    const QString baseEnv = "D:/Anaconda3/python.exe";
    return QFileInfo::exists(baseEnv) ? baseEnv : "python";
}

QString MainWindow::defaultDatasetYaml() const {
    return QDir(defaultWorkspaceRoot()).filePath("data/smoke.yaml");
}

QString MainWindow::defaultImageDir() const {
    return QDir(defaultWorkspaceRoot()).filePath("data/images");
}

QString MainWindow::defaultLabelDir() const {
    const QString root = defaultWorkspaceRoot();
    const QString labelsDir = QDir(root).filePath("data/labels");
    if (QDir(labelsDir).exists()) {
        return labelsDir;
    }
    const QString labelDir = QDir(root).filePath("data/label");
    if (QDir(labelDir).exists()) {
        return labelDir;
    }
    const QString label1Dir = QDir(root).filePath("data/label1");
    if (QDir(label1Dir).exists()) {
        return label1Dir;
    }
    return labelsDir;
}

QString MainWindow::defaultWeightsPath() const {
    const QString best = QDir(defaultWorkspaceRoot()).filePath("runs/evolution/weights/best.pt");
    if (QFileInfo::exists(best)) {
        return best;
    }
    const QString yantou = QDir(defaultWorkspaceRoot()).filePath("weights/yantou.pt");
    if (QFileInfo::exists(yantou)) {
        return yantou;
    }
    return QDir(defaultWorkspaceRoot()).filePath("weights/yolov5s.pt");
}

QString MainWindow::currentBestWeightsPath() const {
    const QString workspaceRoot = workspaceRootEdit ? workspaceRootEdit->text().trimmed() : defaultWorkspaceRoot();
    const QString best = QDir(workspaceRoot).filePath("runs/evolution/weights/best.pt");
    if (QFileInfo::exists(best)) {
        return best;
    }
    const QString yantou = QDir(workspaceRoot).filePath("weights/yantou.pt");
    if (QFileInfo::exists(yantou)) {
        return yantou;
    }
    const QString yolo = QDir(workspaceRoot).filePath("weights/yolov5s.pt");
    if (QFileInfo::exists(yolo)) {
        return yolo;
    }
    return defaultWeightsPath();
}

QString MainWindow::pythonQuotedPath(const QString &path) const {
    QString normalized = QDir::fromNativeSeparators(QFileInfo(path).absoluteFilePath());
    normalized.replace('\'', "\\'");
    return normalized;
}

void MainWindow::loadDefaults() {
    workspaceRootEdit->setText(defaultWorkspaceRoot());
    pythonPathEdit->setText(defaultPythonExecutable());

    annotationYamlEdit->setText(defaultDatasetYaml());
    annotationImageDirEdit->setText(defaultImageDir());
    annotationLabelDirEdit->setText(defaultLabelDir());
    datasetPathEdit->setText(defaultDatasetYaml());
    quantModelEdit->setText(currentBestWeightsPath());
    analysisModelEdit->setText(currentBestWeightsPath());
    loadTrainValFromYaml();

    loadClassNamesFromYaml();
    refreshClassWidgets();
    populateImageList();
    refreshDatasetStats();
    refreshTrainingHistory();
    refreshInferenceHistory();
    onInferenceModeChanged(analysisModeComboBox ? analysisModeComboBox->currentIndex() : 0);
}

void MainWindow::populateImageList() {
    currentFolder = annotationImageDirEdit->text().trimmed();
    imageListWidget->clear();

    QDir dir(currentFolder);
    if (!dir.exists()) {
        showStatusMessage("图片目录不存在，请重新选择。");
        return;
    }

    const QFileInfoList fileList = dir.entryInfoList(imageNameFilters(), QDir::Files, QDir::Name);
    for (const QFileInfo &fileInfo : fileList) {
        imageListWidget->addItem(fileInfo.fileName());
    }

    if (imageListWidget->count() > 0) {
        imageListWidget->setCurrentRow(0);
        currentImagePath = dir.filePath(imageListWidget->item(0)->text());
        loadCurrentImageAndAnnotations();
    } else {
        drawLabel->clearBoxes();
        currentImagePath.clear();
    }
}

void MainWindow::loadCurrentImageAndAnnotations() {
    if (currentImagePath.isEmpty()) {
        return;
    }

    const QPixmap pixmap(currentImagePath);
    if (pixmap.isNull()) {
        QMessageBox::warning(this, "加载失败", "无法读取图片: " + currentImagePath);
        return;
    }

    QList<BoundingBox> loadedBoxes;
    const QString txtPath = QDir(annotationLabelDirEdit->text()).filePath(QFileInfo(currentImagePath).completeBaseName() + ".txt");
    QFile file(txtPath);
    if (file.exists() && file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        const QString content = QString::fromUtf8(file.readAll());
        const QStringList lines = content.split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
        for (const QString &line : lines) {
            const QStringList parts = line.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
            if (parts.size() != 5) {
                continue;
            }
            const int classId = parts[0].toInt();
            const double cx = parts[1].toDouble();
            const double cy = parts[2].toDouble();
            const double bw = parts[3].toDouble();
            const double bh = parts[4].toDouble();

            const int x = qRound((cx - bw / 2.0) * pixmap.width());
            const int y = qRound((cy - bh / 2.0) * pixmap.height());
            const int w = qRound(bw * pixmap.width());
            const int h = qRound(bh * pixmap.height());
            loadedBoxes.append({classId, QRect(x, y, w, h)});
        }
    }

    QSignalBlocker blocker(drawLabel);
    drawLabel->setImagePixmap(pixmap);
    drawLabel->setBoxes(loadedBoxes);
    blocker.unblock();

    resetAnnotationHistory(loadedBoxes);
    refreshAnnotationList();
    showStatusMessage("已加载图片: " + QFileInfo(currentImagePath).fileName());
}

void MainWindow::loadClassNamesFromYaml() {
    classNames.clear();
    QFile file(annotationYamlEdit->text().trimmed());
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        classNames << "smoke";
        return;
    }

    const QString content = QString::fromUtf8(file.readAll());
    const QStringList lines = content.split('\n');
    bool readingList = false;
    for (const QString &rawLine : lines) {
        const QString line = rawLine.trimmed();
        if (line.startsWith('#') || line.isEmpty()) {
            if (!readingList) {
                continue;
            }
        }

        if (!readingList && line.startsWith("names:")) {
            const QString inlineValue = line.section(':', 1).trimmed();
            if (inlineValue.startsWith('[')) {
                classNames = parseNamesInline(inlineValue);
                break;
            }
            readingList = true;
            continue;
        }

        if (readingList) {
            if (line.startsWith('-')) {
                classNames << line.mid(1).trimmed();
            } else if (!line.isEmpty()) {
                break;
            }
        }
    }

    if (classNames.isEmpty()) {
        classNames << "smoke";
    }
}

bool MainWindow::saveClassNamesToYaml() {
    const QString yamlPath = annotationYamlEdit->text().trimmed();
    QFile file(yamlPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return false;
    }

    QStringList lines = QString::fromUtf8(file.readAll()).split('\n');
    file.close();

    QStringList newLines;
    bool ncWritten = false;
    bool namesWritten = false;
    bool skipNameList = false;

    for (const QString &line : lines) {
        const QString trimmed = line.trimmed();
        if (skipNameList) {
            if (trimmed.startsWith('-')) {
                continue;
            }
            skipNameList = false;
        }

        if (trimmed.startsWith("nc:")) {
            newLines << QString("nc: %1").arg(classNames.size());
            ncWritten = true;
            continue;
        }

        if (trimmed.startsWith("names:")) {
            QStringList quotedNames;
            for (const QString &name : classNames) {
                quotedNames << QString("'%1'").arg(name);
            }
            newLines << QString("names: [%1]").arg(quotedNames.join(", "));
            namesWritten = true;
            if (!trimmed.contains('[')) {
                skipNameList = true;
            }
            continue;
        }

        newLines << line;
    }

    if (!ncWritten) {
        newLines << QString("nc: %1").arg(classNames.size());
    }
    if (!namesWritten) {
        QStringList quotedNames;
        for (const QString &name : classNames) {
            quotedNames << QString("'%1'").arg(name);
        }
        newLines << QString("names: [%1]").arg(quotedNames.join(", "));
    }

    if (!file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::Truncate)) {
        return false;
    }
    file.write(newLines.join('\n').toUtf8());
    file.close();
    return true;
}

void MainWindow::loadTrainValFromYaml() {
    if (!trainSetEdit || !valSetEdit) {
        return;
    }

    QString trainValue = "data/train.txt";
    QString valValue = "data/val.txt";
    QFile file(datasetPathEdit->text().trimmed());
    if (file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        const QStringList lines = QString::fromUtf8(file.readAll()).split('\n');
        for (const QString &rawLine : lines) {
            const QString line = rawLine.trimmed();
            if (line.startsWith("train:")) {
                trainValue = line.section(':', 1).trimmed();
            } else if (line.startsWith("val:")) {
                valValue = line.section(':', 1).trimmed();
            }
        }
    }

    trainSetEdit->setText(trainValue);
    valSetEdit->setText(valValue);
}

bool MainWindow::saveTrainValToYaml() {
    const QString yamlPath = datasetPathEdit->text().trimmed();
    QFile file(yamlPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return false;
    }

    QStringList lines = QString::fromUtf8(file.readAll()).split('\n');
    file.close();

    bool trainWritten = false;
    bool valWritten = false;
    for (QString &line : lines) {
        const QString trimmed = line.trimmed();
        if (trimmed.startsWith("train:")) {
            line = QString("train: %1").arg(trainSetEdit->text().trimmed());
            trainWritten = true;
        } else if (trimmed.startsWith("val:")) {
            line = QString("val: %1").arg(valSetEdit->text().trimmed());
            valWritten = true;
        }
    }

    if (!trainWritten) {
        lines << QString("train: %1").arg(trainSetEdit->text().trimmed());
    }
    if (!valWritten) {
        lines << QString("val: %1").arg(valSetEdit->text().trimmed());
    }

    if (!file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::Truncate)) {
        return false;
    }
    file.write(lines.join('\n').toUtf8());
    file.close();
    return true;
}

void MainWindow::refreshClassWidgets() {
    QSignalBlocker blocker(classComboBox);
    classComboBox->clear();
    for (int index = 0; index < classNames.size(); ++index) {
        classComboBox->addItem(QString("%1 - %2").arg(index).arg(classNames.at(index)));
    }
    if (!classNames.isEmpty()) {
        classComboBox->setCurrentIndex(0);
        drawLabel->currentClassId = 0;
    }
}

void MainWindow::refreshAnnotationList() {
    QSignalBlocker blocker(boxListWidget);
    boxListWidget->clear();

    const QList<BoundingBox> boxes = drawLabel->getBoxes();
    for (int index = 0; index < boxes.size(); ++index) {
        const BoundingBox &box = boxes.at(index);
        const QString className = box.classId < classNames.size() ? classNames.at(box.classId) : QString("class_%1").arg(box.classId);
        boxListWidget->addItem(
            QString("#%1 | %2 | X:%3 Y:%4 W:%5 H:%6")
                .arg(index + 1)
                .arg(className)
                .arg(box.rect.x())
                .arg(box.rect.y())
                .arg(box.rect.width())
                .arg(box.rect.height())
            );
    }

    if (drawLabel->selectedIndex() >= 0 && drawLabel->selectedIndex() < boxListWidget->count()) {
        boxListWidget->setCurrentRow(drawLabel->selectedIndex());
    }
    refreshBoxEditorFromSelection();
}

void MainWindow::refreshBoxEditorFromSelection() {
    const QList<BoundingBox> boxes = drawLabel->getBoxes();
    const int index = drawLabel->selectedIndex();
    const bool hasSelection = index >= 0 && index < boxes.size();

    for (QSpinBox *spin : {boxXSpin, boxYSpin, boxWSpin, boxHSpin}) {
        if (spin) {
            spin->setEnabled(hasSelection);
        }
    }
    if (!hasSelection) {
        if (boxXSpin) boxXSpin->setValue(0);
        if (boxYSpin) boxYSpin->setValue(0);
        if (boxWSpin) boxWSpin->setValue(1);
        if (boxHSpin) boxHSpin->setValue(1);
        return;
    }

    const QRect rect = boxes.at(index).rect;
    QSignalBlocker blockX(boxXSpin);
    QSignalBlocker blockY(boxYSpin);
    QSignalBlocker blockW(boxWSpin);
    QSignalBlocker blockH(boxHSpin);
    boxXSpin->setValue(rect.x());
    boxYSpin->setValue(rect.y());
    boxWSpin->setValue(rect.width());
    boxHSpin->setValue(rect.height());
}

void MainWindow::resetAnnotationHistory(const QList<BoundingBox> &boxes) {
    annotationUndoStack.clear();
    annotationRedoStack.clear();
    currentAnnotationSnapshot = boxes;
    updateAnnotationHistoryButtons();
}

void MainWindow::pushAnnotationSnapshot(const QList<BoundingBox> &boxes) {
    if (annotationHistoryLocked || sameBoxes(currentAnnotationSnapshot, boxes)) {
        return;
    }
    annotationUndoStack.append(currentAnnotationSnapshot);
    currentAnnotationSnapshot = boxes;
    annotationRedoStack.clear();
    updateAnnotationHistoryButtons();
}

void MainWindow::applyAnnotationSnapshot(const QList<BoundingBox> &boxes) {
    annotationHistoryLocked = true;
    drawLabel->setBoxes(boxes);
    annotationHistoryLocked = false;
    currentAnnotationSnapshot = boxes;
    refreshAnnotationList();
    updateAnnotationHistoryButtons();
}

void MainWindow::updateAnnotationHistoryButtons() {
    if (annotationUndoBtn) {
        annotationUndoBtn->setEnabled(!annotationUndoStack.isEmpty());
    }
    if (annotationRedoBtn) {
        annotationRedoBtn->setEnabled(!annotationRedoStack.isEmpty());
    }
}

void MainWindow::refreshDatasetStats() {
    const QDir imageDir(annotationImageDirEdit->text().trimmed());
    const QDir labelDir(annotationLabelDirEdit->text().trimmed());

    const int imageCount = imageDir.exists() ? imageDir.entryList(imageNameFilters(), QDir::Files).size() : 0;
    const QStringList labelFiles = labelDir.exists() ? labelDir.entryList({"*.txt"}, QDir::Files) : QStringList();
    int totalBoxes = 0;
    for (const QString &labelFileName : labelFiles) {
        QFile file(labelDir.filePath(labelFileName));
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            continue;
        }
        const QStringList lines = QString::fromUtf8(file.readAll()).split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
        totalBoxes += lines.size();
    }

    annotationStatsLabel->setText(
        QString("图片总数: %1\n已标注文件: %2\n目标框总数: %3\n类别数: %4\n当前类别: %5")
            .arg(imageCount)
            .arg(labelFiles.size())
            .arg(totalBoxes)
            .arg(classNames.size())
            .arg(classNames.join(", "))
        );
}

TrainingMetrics MainWindow::parseTrainingMetrics(const QString &resultsPath) const {
    TrainingMetrics metrics;
    QFile file(resultsPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return metrics;
    }

    const QStringList lines = QString::fromUtf8(file.readAll()).split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
    for (int index = lines.size() - 1; index >= 0; --index) {
        const QStringList parts = lines.at(index).split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
        if (parts.size() < 15) {
            continue;
        }
        bool ok = false;
        metrics.precision = parts.at(parts.size() - 7).toDouble(&ok);
        if (!ok) {
            continue;
        }
        metrics.recall = parts.at(parts.size() - 6).toDouble();
        metrics.map50 = parts.at(parts.size() - 5).toDouble();
        metrics.map95 = parts.at(parts.size() - 4).toDouble();
        break;
    }
    return metrics;
}

QVector<double> MainWindow::parseMetricSeries(const QString &resultsPath, int columnFromEnd) const {
    QVector<double> values;
    QFile file(resultsPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return values;
    }

    const QStringList lines = QString::fromUtf8(file.readAll()).split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
    for (const QString &line : lines) {
        const QStringList parts = line.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
        const int columnIndex = parts.size() - columnFromEnd;
        if (parts.size() < 15 || columnIndex < 0 || columnIndex >= parts.size()) {
            continue;
        }
        bool ok = false;
        const double value = parts.at(columnIndex).toDouble(&ok);
        if (ok) {
            values.append(value);
        }
    }
    return values;
}

QVector<double> MainWindow::parsePrecisionSeries(const QString &resultsPath) const {
    return parseMetricSeries(resultsPath, 7);
}

QVector<double> MainWindow::parseRecallSeries(const QString &resultsPath) const {
    return parseMetricSeries(resultsPath, 6);
}

QPixmap MainWindow::buildMetricChart(const QVector<double> &precisionValues, const QVector<double> &recallValues, const QSize &size) const {
    const int width = qMax(size.width(), 720);
    const int height = qMax(size.height(), 340);
    QPixmap pixmap(width, height);
    pixmap.fill(Qt::white);

    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing, true);

    const QRect chartRect(76, 34, width - 120, height - 98);
    painter.setPen(QPen(QColor("#cbd5e1"), 1));
    for (int i = 0; i <= 4; ++i) {
        const int y = chartRect.top() + i * chartRect.height() / 4;
        painter.drawLine(chartRect.left(), y, chartRect.right(), y);
    }

    painter.setPen(QPen(QColor("#0f172a"), 2));
    painter.drawRect(chartRect);
    painter.drawText(24, chartRect.top() + 5, "1.0");
    painter.drawText(24, chartRect.center().y() + 5, "0.5");
    painter.drawText(24, chartRect.bottom() + 5, "0.0");
    painter.drawText(chartRect.left(), height - 24, "训练轮次");
    painter.drawText(chartRect.right() - 120, 22, "Accuracy / Recall");

    if (precisionValues.isEmpty() && recallValues.isEmpty()) {
        painter.setPen(QColor("#64748b"));
        painter.drawText(chartRect, Qt::AlignCenter, "暂无 Accuracy / Recall 数据");
        return pixmap;
    }

    auto drawSeries = [&](const QVector<double> &values, const QColor &color, const QString &name, int legendY) {
        if (values.isEmpty()) {
            return;
        }
        QPolygonF polyline;
        const int count = values.size();
        for (int i = 0; i < count; ++i) {
            const double xRatio = count == 1 ? 0.5 : static_cast<double>(i) / static_cast<double>(count - 1);
            const double yRatio = qBound(0.0, values.at(i), 1.0);
            const qreal x = chartRect.left() + xRatio * chartRect.width();
            const qreal y = chartRect.bottom() - yRatio * chartRect.height();
            polyline << QPointF(x, y);
        }
        painter.setPen(QPen(color, 3));
        painter.drawPolyline(polyline);
        painter.setBrush(color);
        for (const QPointF &point : polyline) {
            painter.drawEllipse(point, 3, 3);
        }
        painter.setPen(color);
        painter.setBrush(color);
        painter.drawRect(chartRect.right() - 150, legendY - 9, 18, 8);
        painter.setPen(QColor("#0f172a"));
        painter.drawText(chartRect.right() - 126, legendY, QString("%1: %2").arg(name, formatMetric(values.last())));
    };

    drawSeries(precisionValues, QColor("#2563eb"), "Accuracy", 52);
    drawSeries(recallValues, QColor("#16a34a"), "Recall", 76);

    const int maxCount = qMax(precisionValues.size(), recallValues.size());
    painter.setPen(QColor("#0f172a"));
    painter.drawText(chartRect.left(), chartRect.bottom() + 24, "1");
    painter.drawText(chartRect.right() - 18, chartRect.bottom() + 24, QString::number(qMax(maxCount, 1)));
    return pixmap;
}

void MainWindow::setTrainMetricLabels(const TrainingMetrics &metrics) {
    if (accuracyValueLabel) {
        accuracyValueLabel->setText(formatMetric(metrics.precision));
    }
    if (recallValueLabel) {
        recallValueLabel->setText(formatMetric(metrics.recall));
    }
}

void MainWindow::loadTrainingArtifacts() {
    if (currentTrainLogDir.isEmpty()) {
        return;
    }

    const QString resultsPath = QDir(currentTrainLogDir).filePath("results.txt");
    const QString bestModelPath = QDir(currentTrainLogDir).filePath("weights/best.pt");
    setTrainMetricLabels(parseTrainingMetrics(resultsPath));
    bestModelLabel->setText("最佳模型: " + QDir::toNativeSeparators(bestModelPath));

    const QPixmap metricChart = buildMetricChart(parsePrecisionSeries(resultsPath), parseRecallSeries(resultsPath), QSize(920, 380));
    if (!metricChart.isNull()) {
        trainPlotLabel->setPixmap(metricChart);
        trainPlotLabel->resize(metricChart.size());
        trainPlotLabel->setStyleSheet("background:white;border:1px solid #cbd5e1;");
    } else {
        trainPlotLabel->setText("未找到 Accuracy / Recall 数据");
    }
}

void MainWindow::initDatabase() {
    const QString dbPath = QDir(QDir::homePath()).filePath("Documents/untitled1/qt_workstation.db");
    database = QSqlDatabase::addDatabase("QSQLITE");
    database.setDatabaseName(dbPath);

    if (!database.open()) {
        QMessageBox::warning(this, "数据库初始化失败", database.lastError().text());
        return;
    }

    QSqlQuery query(database);
    query.exec("CREATE TABLE IF NOT EXISTS training_runs ("
               "id INTEGER PRIMARY KEY AUTOINCREMENT,"
               "run_name TEXT,"
               "status TEXT,"
               "started_at TEXT,"
               "finished_at TEXT,"
               "log_dir TEXT,"
               "weights_path TEXT,"
               "precision REAL,"
               "recall REAL,"
               "map50 REAL,"
               "map95 REAL)");

    query.exec("CREATE TABLE IF NOT EXISTS inference_runs ("
               "id INTEGER PRIMARY KEY AUTOINCREMENT,"
               "model_path TEXT,"
               "source_path TEXT,"
               "output_path TEXT,"
               "detection_count INTEGER,"
               "elapsed_ms REAL,"
               "created_at TEXT,"
               "details_json TEXT)");
}

void MainWindow::refreshTrainingHistory() {
    if (!database.isOpen()) {
        return;
    }

    trainHistoryTable->setRowCount(0);
    QSqlQuery query(database);
    query.exec("SELECT run_name, status, precision, recall, finished_at FROM training_runs ORDER BY id DESC LIMIT 10");
    int row = 0;
    while (query.next()) {
        trainHistoryTable->insertRow(row);
        trainHistoryTable->setItem(row, 0, new QTableWidgetItem(query.value(0).toString()));
        trainHistoryTable->setItem(row, 1, new QTableWidgetItem(query.value(1).toString()));
        trainHistoryTable->setItem(row, 2, new QTableWidgetItem(formatMetric(query.value(2).toDouble())));
        trainHistoryTable->setItem(row, 3, new QTableWidgetItem(formatMetric(query.value(3).toDouble())));
        trainHistoryTable->setItem(row, 4, new QTableWidgetItem(query.value(4).toString()));
        ++row;
    }
}

void MainWindow::refreshInferenceHistory() {
    if (!database.isOpen()) {
        return;
    }

    inferHistoryTable->setRowCount(0);
    QSqlQuery query(database);
    query.exec("SELECT model_path, source_path, detection_count, elapsed_ms, created_at FROM inference_runs ORDER BY id DESC LIMIT 10");
    int row = 0;
    while (query.next()) {
        inferHistoryTable->insertRow(row);
        inferHistoryTable->setItem(row, 0, new QTableWidgetItem(QFileInfo(query.value(0).toString()).fileName()));
        inferHistoryTable->setItem(row, 1, new QTableWidgetItem(QFileInfo(query.value(1).toString()).fileName()));
        inferHistoryTable->setItem(row, 2, new QTableWidgetItem(QString::number(query.value(2).toInt())));
        inferHistoryTable->setItem(row, 3, new QTableWidgetItem(QString::number(query.value(3).toDouble(), 'f', 2)));
        inferHistoryTable->setItem(row, 4, new QTableWidgetItem(query.value(4).toString()));
        ++row;
    }
}

void MainWindow::saveTrainingRecord(const QString &status, const TrainingMetrics &metrics) {
    if (!database.isOpen()) {
        return;
    }

    QSqlQuery query(database);
    query.prepare("INSERT INTO training_runs "
                  "(run_name, status, started_at, finished_at, log_dir, weights_path, precision, recall, map50, map95) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)");
    query.addBindValue(currentTrainRunName);
    query.addBindValue(status);
    query.addBindValue(currentTrainStartTime);
    query.addBindValue(QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss"));
    query.addBindValue(currentTrainLogDir);
    const QString bestPath = QDir(currentTrainLogDir).filePath("weights/best.pt");
    const QString lastPath = QDir(currentTrainLogDir).filePath("weights/last.pt");
    query.addBindValue(QFileInfo::exists(bestPath) ? bestPath : lastPath);
    query.addBindValue(metrics.precision < 0.0 ? QVariant() : QVariant(metrics.precision));
    query.addBindValue(metrics.recall < 0.0 ? QVariant() : QVariant(metrics.recall));
    query.addBindValue(metrics.map50 < 0.0 ? QVariant() : QVariant(metrics.map50));
    query.addBindValue(metrics.map95 < 0.0 ? QVariant() : QVariant(metrics.map95));
    query.exec();
}

void MainWindow::saveInferenceRecord(const QString &detailsJson, int detectionCount, double elapsedMs, const QString &outputPath, const QString &sourcePath) {
    if (!database.isOpen()) {
        return;
    }

    QSqlQuery query(database);
    query.prepare("INSERT INTO inference_runs "
                  "(model_path, source_path, output_path, detection_count, elapsed_ms, created_at, details_json) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?)");
    const QString resolvedSourcePath = sourcePath.isEmpty() ? testImageEdit->text().trimmed() : sourcePath;
    query.addBindValue(analysisModelEdit->text().trimmed());
    query.addBindValue(resolvedSourcePath);
    query.addBindValue(outputPath);
    query.addBindValue(detectionCount);
    query.addBindValue(elapsedMs);
    query.addBindValue(QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss"));
    query.addBindValue(detailsJson);
    query.exec();
}

void MainWindow::setAnalysisSourcePixmap(const QPixmap &pixmap) {
    currentSourcePixmap = pixmap;
    analysisZoomFactor = 1.0;
    analysisRotation = 0;
    updateAnalysisPreview();
}

void MainWindow::setAnalysisResultPixmap(const QPixmap &pixmap) {
    currentResultPixmap = pixmap;
    updateAnalysisPreview();
}

void MainWindow::updateAnalysisPreview() {
    auto updateLabel = [this](QLabel *label, const QPixmap &pixmap, const QString &placeholder) {
        if (!label) {
            return;
        }
        if (pixmap.isNull()) {
            label->setPixmap(QPixmap());
            label->setText(placeholder);
            label->setStyleSheet("background:#111827;color:#94a3b8;border:2px dashed #475569;min-width:520px;min-height:360px;");
            return;
        }

        QTransform transform;
        transform.rotate(analysisRotation);
        const QPixmap transformed = pixmap.transformed(transform, Qt::SmoothTransformation);
        const QSize scaledSize = transformed.size() * analysisZoomFactor;
        const QPixmap preview = transformed.scaled(scaledSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
        label->setText(QString());
        label->setPixmap(preview);
        label->resize(preview.size());
        label->setStyleSheet("background:#000000;border:1px solid #475569;");
    };

    updateLabel(sourceImageLabel, currentSourcePixmap, "选择图片后在此显示原图");
    updateLabel(resultImageLabel, currentResultPixmap, "点击开始推理后在此显示结果图");
}

void MainWindow::showStatusMessage(const QString &message) {
    statusBar()->showMessage(message, 5000);
}

void MainWindow::appendLog(QTextEdit *edit, const QString &text) {
    if (text.isEmpty()) {
        return;
    }
    edit->moveCursor(QTextCursor::End);
    edit->insertPlainText(text);
    if (!text.endsWith('\n')) {
        edit->insertPlainText("\n");
    }
    edit->moveCursor(QTextCursor::End);
}

QStringList MainWindow::collectImagesFromFolder(const QString &folderPath) const {
    QStringList paths;
    QDir dir(folderPath);
    if (!dir.exists()) {
        return paths;
    }

    const QFileInfoList files = dir.entryInfoList(imageNameFilters(), QDir::Files, QDir::Name);
    for (const QFileInfo &fileInfo : files) {
        paths << fileInfo.absoluteFilePath();
    }
    return paths;
}

QStringList MainWindow::resolveInferenceSources() const {
    const QString sourceText = testImageEdit ? testImageEdit->text().trimmed() : QString();
    if (sourceText.isEmpty()) {
        return QStringList();
    }

    QFileInfo info(sourceText);
    if (info.isDir()) {
        return collectImagesFromFolder(info.absoluteFilePath());
    }
    if (info.isFile()) {
        return QStringList{info.absoluteFilePath()};
    }
    return QStringList();
}

void MainWindow::updateInferenceNavigationButtons() {
    const int total = inferenceSourcePaths.size();
    const bool multiple = total > 1;
    if (prevInferenceBtn) {
        prevInferenceBtn->setEnabled(multiple && currentInferenceIndex > 0);
    }
    if (nextInferenceBtn) {
        nextInferenceBtn->setEnabled(multiple && currentInferenceIndex >= 0 && currentInferenceIndex < total - 1);
    }
    if (inferenceIndexLabel) {
        inferenceIndexLabel->setText(total > 0 && currentInferenceIndex >= 0
                                         ? QString("%1 / %2").arg(currentInferenceIndex + 1).arg(total)
                                         : QString("0 / 0"));
    }
}

void MainWindow::displayInferenceResultAt(int index) {
    if (index < 0 || index >= inferenceSourcePaths.size()) {
        currentInferenceIndex = -1;
        updateInferenceNavigationButtons();
        return;
    }

    currentInferenceIndex = index;
    const QString sourcePath = inferenceSourcePaths.at(index);
    setAnalysisSourcePixmap(QPixmap(sourcePath));

    if (index < inferenceOutputPaths.size()) {
        const QPixmap resultPixmap(inferenceOutputPaths.at(index));
        if (!resultPixmap.isNull()) {
            setAnalysisResultPixmap(resultPixmap);
        } else {
            setAnalysisResultPixmap(QPixmap());
            resultImageLabel->setText("当前结果图无法读取。\n" + inferenceOutputPaths.at(index));
        }
    } else {
        setAnalysisResultPixmap(QPixmap());
    }

    inferResultTable->setRowCount(0);
    if (index < inferenceDetectionsList.size()) {
        const QJsonArray detections = inferenceDetectionsList.at(index);
        for (int row = 0; row < detections.size(); ++row) {
            const QJsonObject det = detections.at(row).toObject();
            inferResultTable->insertRow(row);
            inferResultTable->setItem(row, 0, new QTableWidgetItem(det.value("class_name").toString()));
            inferResultTable->setItem(row, 1, new QTableWidgetItem(QString::number(det.value("confidence").toDouble(), 'f', 3)));
            inferResultTable->setItem(row, 2, new QTableWidgetItem(QString::fromUtf8(QJsonDocument(det.value("bbox").toArray()).toJson(QJsonDocument::Compact))));
        }
    }

    updateInferenceNavigationButtons();
    showStatusMessage(QString("当前显示第 %1 / %2 张：%3")
                          .arg(currentInferenceIndex + 1)
                          .arg(inferenceSourcePaths.size())
                          .arg(QFileInfo(sourcePath).fileName()));
}

void MainWindow::onOpenFolderClicked() {
    const QString path = QFileDialog::getExistingDirectory(this, "选择图片目录", annotationImageDirEdit->text());
    if (path.isEmpty()) {
        return;
    }
    annotationImageDirEdit->setText(path);
    populateImageList();
    refreshDatasetStats();
}

void MainWindow::onSelectLabelDirClicked() {
    const QString path = QFileDialog::getExistingDirectory(this, "选择标签目录", annotationLabelDirEdit->text());
    if (path.isEmpty()) {
        return;
    }
    annotationLabelDirEdit->setText(path);
    if (!currentImagePath.isEmpty()) {
        loadCurrentImageAndAnnotations();
    }
    refreshDatasetStats();
}

void MainWindow::onSelectYamlClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择数据集 YAML", annotationYamlEdit->text(), "YAML Files (*.yaml *.yml)");
    if (path.isEmpty()) {
        return;
    }
    annotationYamlEdit->setText(path);
    datasetPathEdit->setText(path);
    loadTrainValFromYaml();
    loadClassNamesFromYaml();
    refreshClassWidgets();
    refreshDatasetStats();
}

void MainWindow::onImageSelected(QListWidgetItem *item) {
    if (!item) {
        return;
    }
    currentImagePath = QDir(annotationImageDirEdit->text()).filePath(item->text());
    loadCurrentImageAndAnnotations();
}

void MainWindow::onBoxDrawn(int, QRect) {
    refreshAnnotationList();
    showStatusMessage("已新增目标框，点击“保存 YOLO 标签”写回标注文件。");
}

void MainWindow::onAnnotationBoxesChanged() {
    refreshAnnotationList();
    pushAnnotationSnapshot(drawLabel->getBoxes());
}

void MainWindow::onAnnotationSelectionChanged(int index) {
    QSignalBlocker blocker(boxListWidget);
    if (index >= 0 && index < boxListWidget->count()) {
        boxListWidget->setCurrentRow(index);
        const QList<BoundingBox> boxes = drawLabel->getBoxes();
        if (index < boxes.size() && boxes.at(index).classId < classComboBox->count()) {
            classComboBox->setCurrentIndex(boxes.at(index).classId);
        }
    } else {
        boxListWidget->clearSelection();
    }
    refreshBoxEditorFromSelection();
}

void MainWindow::onBoxListSelectionChanged() {
    drawLabel->setSelectedIndex(boxListWidget->currentRow());
    refreshBoxEditorFromSelection();
}

void MainWindow::onSaveAnnotationClicked() {
    if (currentImagePath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择一张图片。");
        return;
    }

    QDir labelDir(annotationLabelDirEdit->text());
    if (!labelDir.exists()) {
        labelDir.mkpath(".");
    }

    const QPixmap pixmap(currentImagePath);
    if (pixmap.isNull()) {
        QMessageBox::warning(this, "提示", "当前图片无效，无法保存标注。");
        return;
    }

    const QString txtPath = labelDir.filePath(QFileInfo(currentImagePath).completeBaseName() + ".txt");
    QFile file(txtPath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::Truncate)) {
        QMessageBox::warning(this, "提示", "无法写入标签文件: " + txtPath);
        return;
    }

    QTextStream out(&file);
    const QList<BoundingBox> boxes = drawLabel->getBoxes();
    for (const BoundingBox &box : boxes) {
        const double cx = (box.rect.x() + box.rect.width() / 2.0) / pixmap.width();
        const double cy = (box.rect.y() + box.rect.height() / 2.0) / pixmap.height();
        const double bw = box.rect.width() / static_cast<double>(pixmap.width());
        const double bh = box.rect.height() / static_cast<double>(pixmap.height());
        out << box.classId << " "
            << QString::number(cx, 'f', 6) << " "
            << QString::number(cy, 'f', 6) << " "
            << QString::number(bw, 'f', 6) << " "
            << QString::number(bh, 'f', 6) << "\n";
    }
    file.close();

    refreshDatasetStats();
    showStatusMessage("标注已保存到: " + QDir::toNativeSeparators(txtPath));
}

void MainWindow::onClearBoxesClicked() {
    if (QMessageBox::question(this, "确认", "确定清空当前图片的全部标注框吗？") == QMessageBox::Yes) {
        drawLabel->clearBoxes();
        refreshAnnotationList();
    }
}

void MainWindow::onDeleteSelectedBoxClicked() {
    drawLabel->deleteSelectedBox();
}

void MainWindow::onApplyCurrentClassToSelectedBox() {
    drawLabel->updateSelectedClass(classComboBox->currentIndex());
    refreshAnnotationList();
}

void MainWindow::onApplyBoxGeometryClicked() {
    if (drawLabel->selectedIndex() < 0) {
        QMessageBox::information(this, "提示", "请先选中一个标注框。");
        return;
    }
    drawLabel->updateSelectedRect(QRect(boxXSpin->value(), boxYSpin->value(), boxWSpin->value(), boxHSpin->value()));
    refreshAnnotationList();
}

void MainWindow::onUndoAnnotationClicked() {
    if (annotationUndoStack.isEmpty()) {
        return;
    }
    annotationRedoStack.append(currentAnnotationSnapshot);
    const QList<BoundingBox> boxes = annotationUndoStack.takeLast();
    applyAnnotationSnapshot(boxes);
}

void MainWindow::onRedoAnnotationClicked() {
    if (annotationRedoStack.isEmpty()) {
        return;
    }
    annotationUndoStack.append(currentAnnotationSnapshot);
    const QList<BoundingBox> boxes = annotationRedoStack.takeLast();
    applyAnnotationSnapshot(boxes);
}

void MainWindow::onAddClassClicked() {
    bool ok = false;
    const QString name = QInputDialog::getText(this, "新增类别", "输入类别名称：", QLineEdit::Normal, "", &ok);
    if (!ok || name.trimmed().isEmpty()) {
        return;
    }
    classNames << name.trimmed();
    saveClassNamesToYaml();
    refreshClassWidgets();
    refreshDatasetStats();
}

void MainWindow::onRenameClassClicked() {
    if (classComboBox->currentIndex() < 0 || classComboBox->currentIndex() >= classNames.size()) {
        return;
    }
    bool ok = false;
    const int classIndex = classComboBox->currentIndex();
    const QString newName = QInputDialog::getText(this, "重命名类别", "输入新的类别名称：",
                                                  QLineEdit::Normal, classNames.at(classIndex), &ok);
    if (!ok || newName.trimmed().isEmpty()) {
        return;
    }
    classNames[classIndex] = newName.trimmed();
    saveClassNamesToYaml();
    refreshClassWidgets();
    refreshAnnotationList();
    refreshDatasetStats();
}

void MainWindow::onDeleteClassClicked() {
    const int classIndex = classComboBox->currentIndex();
    if (classIndex < 0 || classIndex >= classNames.size()) {
        return;
    }
    if (classNames.size() <= 1) {
        QMessageBox::warning(this, "提示", "至少保留一个类别。");
        return;
    }
    if (QMessageBox::question(this, "确认删除", "删除该类别后，将同步重排标签文件中的类别编号，是否继续？") != QMessageBox::Yes) {
        return;
    }

    const QDir labelDir(annotationLabelDirEdit->text());
    const QStringList txtFiles = labelDir.entryList({"*.txt"}, QDir::Files);
    for (const QString &fileName : txtFiles) {
        QFile file(labelDir.filePath(fileName));
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            continue;
        }
        const QStringList lines = QString::fromUtf8(file.readAll()).split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
        file.close();

        QStringList updatedLines;
        for (const QString &line : lines) {
            QStringList parts = line.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
            if (parts.size() != 5) {
                continue;
            }
            int cls = parts.at(0).toInt();
            if (cls == classIndex) {
                continue;
            }
            if (cls > classIndex) {
                cls -= 1;
            }
            parts[0] = QString::number(cls);
            updatedLines << parts.join(" ");
        }

        if (file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::Truncate)) {
            file.write(updatedLines.join('\n').toUtf8());
            file.close();
        }
    }

    classNames.removeAt(classIndex);
    saveClassNamesToYaml();
    refreshClassWidgets();
    if (!currentImagePath.isEmpty()) {
        loadCurrentImageAndAnnotations();
    }
    refreshDatasetStats();
}

void MainWindow::onSelectWorkspaceClicked() {
    const QString path = QFileDialog::getExistingDirectory(this, "选择 YOLO 工作目录", workspaceRootEdit->text());
    if (path.isEmpty()) {
        return;
    }
    workspaceRootEdit->setText(path);
    const QString yamlPath = QDir(path).filePath("data/smoke.yaml");
    const QString imagePath = QDir(path).filePath("data/images");
    const QString labelDir = QDir(QDir(path).filePath("data/labels")).exists()
                                 ? QDir(path).filePath("data/labels")
                                 : QDir(QDir(path).filePath("data/label")).exists()
                                       ? QDir(path).filePath("data/label")
                                       : QDir(path).filePath("data/label1");
    annotationYamlEdit->setText(yamlPath);
    annotationImageDirEdit->setText(imagePath);
    annotationLabelDirEdit->setText(labelDir);
    datasetPathEdit->setText(yamlPath);
    quantModelEdit->setText(currentBestWeightsPath());
    analysisModelEdit->setText(currentBestWeightsPath());
    loadTrainValFromYaml();
    loadClassNamesFromYaml();
    refreshClassWidgets();
    populateImageList();
    refreshDatasetStats();
    onInferenceModeChanged(analysisModeComboBox ? analysisModeComboBox->currentIndex() : 0);
    showStatusMessage("已切换工作目录: " + QDir::toNativeSeparators(path));
}

void MainWindow::onSelectPythonClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择 Python 解释器", pythonPathEdit->text(), "Python (*.exe)");
    if (!path.isEmpty()) {
        pythonPathEdit->setText(path);
    }
}

void MainWindow::onSelectDatasetClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择训练数据集 YAML", datasetPathEdit->text(), "YAML Files (*.yaml *.yml)");
    if (!path.isEmpty()) {
        datasetPathEdit->setText(path);
        loadTrainValFromYaml();
    }
}

void MainWindow::onSelectTrainSetClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择训练集路径文件", trainSetEdit->text(), "Text Files (*.txt);;All Files (*)");
    if (!path.isEmpty()) {
        trainSetEdit->setText(path);
    }
}

void MainWindow::onSelectValSetClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择验证集路径文件", valSetEdit->text(), "Text Files (*.txt);;All Files (*)");
    if (!path.isEmpty()) {
        valSetEdit->setText(path);
    }
}

void MainWindow::onStartTrainingClicked() {
    if (trainProcess->state() == QProcess::Running) {
        QMessageBox::information(this, "提示", "已有训练任务正在执行。");
        return;
    }

    QDir workDir(workspaceRootEdit->text().trimmed());
    if (!workDir.exists()) {
        QMessageBox::warning(this, "提示", "YOLO 工作目录不存在。");
        return;
    }
    if (!saveTrainValToYaml()) {
        QMessageBox::warning(this, "提示", "无法保存训练集/验证集配置到 YAML，请检查路径。");
        return;
    }

    const QString timestamp = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    currentTrainRunName = "smoke_train_" + timestamp;
    currentTrainLogDir = workDir.filePath("runs/qt_train/" + currentTrainRunName);
    QDir().mkpath(currentTrainLogDir);
    currentTrainStartTime = QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss");

    QStringList args;
    args << "train.py"
         << "--data" << datasetPathEdit->text().trimmed()
         << "--epochs" << QString::number(epochSpin->value())
         << "--batch-size" << QString::number(batchSpin->value())
         << "--logdir" << currentTrainLogDir
         << "--lr0" << QString::number(lrSpin->value(), 'f', 4);

    trainLogEdit->clear();
    appendLog(trainLogEdit, ">>> 启动训练任务...");
    appendLog(trainLogEdit, ">>> 工作目录: " + workDir.path());
    appendLog(trainLogEdit, ">>> 输出目录: " + currentTrainLogDir);
    appendLog(trainLogEdit, ">>> 训练方式: 从头训练（不加载初始权重）");
    appendLog(trainLogEdit, QString(">>> 参数: Epoch=%1, Batch Size=%2, 学习率=%3")
                                .arg(epochSpin->value())
                                .arg(batchSpin->value())
                                .arg(QString::number(lrSpin->value(), 'f', 4)));

    trainProgressBar->setValue(0);
    trainProgressBar->setMaximum(epochSpin->value());
    trainProgressLabel->setText("训练已启动，等待日志输出...");
    setTrainMetricLabels(TrainingMetrics());
    bestModelLabel->setText("最佳模型: -");
    trainPlotLabel->setText("训练进行中，等待 Accuracy / Recall 曲线生成...");
    trainPlotLabel->setPixmap(QPixmap());

    trainProcess->setWorkingDirectory(workDir.path());
    trainProcess->start(pythonPathEdit->text().trimmed(), args);
    startTrainBtn->setEnabled(false);
    startTrainBtn->setText("训练中...");
}

void MainWindow::readTrainLogs() {
    const QString text = QString::fromLocal8Bit(trainProcess->readAllStandardOutput())
    + QString::fromLocal8Bit(trainProcess->readAllStandardError());
    appendLog(trainLogEdit, text);

    QRegularExpression batchRegex(R"((\d+)\s*\/\s*(\d+)\s*\[[0-9:<>]+)");
    QRegularExpressionMatchIterator iterator = batchRegex.globalMatch(text);
    QRegularExpressionMatch lastMatch;
    while (iterator.hasNext()) {
        lastMatch = iterator.next();
    }
    if (lastMatch.hasMatch()) {
        const int currentBatch = lastMatch.captured(1).toInt() + 1;
        const int totalBatch = lastMatch.captured(2).toInt() + 1;
        trainProgressBar->setMaximum(qMax(totalBatch, 1));
        trainProgressBar->setValue(qMin(currentBatch, totalBatch));
        trainProgressLabel->setText(QString("训练进行中：当前批次 %1 / %2").arg(currentBatch).arg(totalBatch));
    }
}

void MainWindow::onTrainFinished(int exitCode, QProcess::ExitStatus) {
    startTrainBtn->setEnabled(true);
    startTrainBtn->setText("开始训练");

    const QString status = exitCode == 0 ? "success" : "failed";
    const TrainingMetrics metrics = parseTrainingMetrics(QDir(currentTrainLogDir).filePath("results.txt"));
    loadTrainingArtifacts();
    saveTrainingRecord(status, metrics);
    refreshTrainingHistory();

    trainProgressLabel->setText(exitCode == 0 ? "训练完成" : "训练异常结束");
    appendLog(trainLogEdit, exitCode == 0 ? ">>> 训练成功结束。" : ">>> 训练异常终止。");
    showStatusMessage(exitCode == 0 ? "训练完成，结果已写入数据库。" : "训练失败，请检查日志。");
}

void MainWindow::onSelectQuantModelClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择待量化模型", quantModelEdit->text(), "PyTorch Weights (*.pt)");
    if (!path.isEmpty()) {
        quantModelEdit->setText(path);
    }
}

void MainWindow::onSelectAnalysisModelClicked() {
    QString filter = "PyTorch Model (*.pt *.torchscript.pt)";
    if (analysisModeComboBox && analysisModeComboBox->currentIndex() == 2) {
        filter = "ONNX Model (*.onnx)";
    }

    const QString path = QFileDialog::getOpenFileName(this, "选择推理模型", analysisModelEdit->text(), filter);
    if (!path.isEmpty()) {
        analysisModelEdit->setText(path);
    }
}

void MainWindow::onSelectTestImageClicked() {
    const QString path = QFileDialog::getOpenFileName(this, "选择测试图片", testImageEdit->text(), "Images (*.png *.jpg *.jpeg *.bmp *.webp)");
    if (!path.isEmpty()) {
        testImageEdit->setText(path);
        testImagePath = path;
        inferenceSourcePaths = QStringList{QFileInfo(path).absoluteFilePath()};
        inferenceOutputPaths.clear();
        inferenceDetectionsList.clear();
        inferenceElapsedTimes.clear();
        currentInferenceBatchMode = false;
        currentInferenceIndex = 0;
        setAnalysisSourcePixmap(QPixmap(path));
        setAnalysisResultPixmap(QPixmap());
        inferResultTable->setRowCount(0);
        updateInferenceNavigationButtons();
        showStatusMessage("已选择测试图片: " + QFileInfo(path).fileName());
    }
}

void MainWindow::onSelectTestFolderClicked() {
    const QString path = QFileDialog::getExistingDirectory(this, "选择待检测图片文件夹", testImageEdit->text());
    if (path.isEmpty()) {
        return;
    }

    const QStringList images = collectImagesFromFolder(path);
    if (images.isEmpty()) {
        QMessageBox::warning(this, "提示", "该文件夹下没有可识别的图片文件。支持 png、jpg、jpeg、bmp、webp。");
        return;
    }

    testImageEdit->setText(path);
    testImagePath.clear();
    inferenceSourcePaths = images;
    inferenceOutputPaths.clear();
    inferenceDetectionsList.clear();
    inferenceElapsedTimes.clear();
    currentInferenceBatchMode = true;
    currentInferenceIndex = 0;
    setAnalysisSourcePixmap(QPixmap(images.first()));
    setAnalysisResultPixmap(QPixmap());
    inferResultTable->setRowCount(0);
    updateInferenceNavigationButtons();
    showStatusMessage(QString("已选择文件夹，共 %1 张图片。点击开始推理后可逐张查看结果。").arg(images.size()));
}

void MainWindow::onInferenceModeChanged(int index) {
    const QString currentModel = analysisModelEdit->text().trimmed();

    if (index == 0) {
        if (currentModel.endsWith(".onnx", Qt::CaseInsensitive)) {
            analysisModelEdit->setText(currentBestWeightsPath());
        }
        return;
    }

    if (index == 1) {
        if (currentQuantizeOutputPath.endsWith("_fp16.pt", Qt::CaseInsensitive)
            || currentQuantizeOutputPath.endsWith(".pt", Qt::CaseInsensitive)) {
            analysisModelEdit->setText(currentQuantizeOutputPath);
        } else if (currentModel.endsWith(".onnx", Qt::CaseInsensitive)) {
            analysisModelEdit->setText(currentBestWeightsPath());
        }
        return;
    }

    if (index == 2) {
        if (!currentModel.endsWith(".onnx", Qt::CaseInsensitive)
            && currentQuantizeOutputPath.endsWith(".onnx", Qt::CaseInsensitive)) {
            analysisModelEdit->setText(currentQuantizeOutputPath);
        }
    }
}

void MainWindow::onStartFp16Clicked() {
    if (quantizeProcess->state() == QProcess::Running) {
        QMessageBox::information(this, "提示", "当前已有导出任务执行中。");
        return;
    }
    if (quantModelEdit->text().trimmed().isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择待量化模型。");
        return;
    }

    currentQuantizeMode = "FP16";
    currentQuantizeOutputPath = QDir(workspaceRootEdit->text()).filePath("runs/qt_export/" + QFileInfo(quantModelEdit->text()).completeBaseName() + "_fp16.pt");
    QDir().mkpath(QFileInfo(currentQuantizeOutputPath).absolutePath());

    QStringList args;
    args << "fp16.py"
         << "--weights" << quantModelEdit->text().trimmed()
         << "--output" << currentQuantizeOutputPath;

    quantizeLogEdit->clear();
    appendLog(quantizeLogEdit, ">>> 启动 FP16 导出...");
    quantizeProcess->setWorkingDirectory(workspaceRootEdit->text().trimmed());
    quantizeProcess->start(pythonPathEdit->text().trimmed(), args);
    fp16Btn->setEnabled(false);
    onnxBtn->setEnabled(false);
}

void MainWindow::onStartOnnxClicked() {
    if (quantizeProcess->state() == QProcess::Running) {
        QMessageBox::information(this, "提示", "当前已有导出任务执行中。");
        return;
    }
    if (quantModelEdit->text().trimmed().isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择待量化模型。");
        return;
    }

    currentQuantizeMode = "ONNX";
    currentQuantizeOutputPath = QDir(workspaceRootEdit->text()).filePath("runs/qt_export/" + QFileInfo(quantModelEdit->text()).completeBaseName() + ".onnx");
    QDir().mkpath(QFileInfo(currentQuantizeOutputPath).absolutePath());

    QStringList args;
    args << "models/export.py"
         << "--weights" << quantModelEdit->text().trimmed()
         << "--img-size" << "640"
         << "--output" << currentQuantizeOutputPath;

    quantizeLogEdit->clear();
    appendLog(quantizeLogEdit, ">>> 启动 ONNX 导出...");
    quantizeProcess->setWorkingDirectory(workspaceRootEdit->text().trimmed());
    quantizeProcess->start(pythonPathEdit->text().trimmed(), args);
    fp16Btn->setEnabled(false);
    onnxBtn->setEnabled(false);
}

void MainWindow::readQuantizeLogs() {
    const QString text = QString::fromLocal8Bit(quantizeProcess->readAllStandardOutput())
    + QString::fromLocal8Bit(quantizeProcess->readAllStandardError());
    appendLog(quantizeLogEdit, text);
}

void MainWindow::onQuantizeFinished(int exitCode, QProcess::ExitStatus) {
    fp16Btn->setEnabled(true);
    onnxBtn->setEnabled(true);

    if (exitCode == 0) {
        appendLog(quantizeLogEdit, QString(">>> %1 导出成功: %2").arg(currentQuantizeMode, QDir::toNativeSeparators(currentQuantizeOutputPath)));
        analysisModelEdit->setText(currentQuantizeOutputPath);
        if (currentQuantizeMode == "ONNX" && analysisModeComboBox) {
            analysisModeComboBox->setCurrentIndex(2);
        } else if (currentQuantizeMode == "FP16" && analysisModeComboBox) {
            analysisModeComboBox->setCurrentIndex(1);
        }
        showStatusMessage(currentQuantizeMode + " 导出完成。");
    } else {
        appendLog(quantizeLogEdit, ">>> 导出失败，请检查环境依赖与日志。");
        showStatusMessage(currentQuantizeMode + " 导出失败。");
    }
}

void MainWindow::onStartInferenceClicked() {
    if (inferProcess->state() == QProcess::Running) {
        QMessageBox::information(this, "提示", "当前已有推理任务执行中。");
        return;
    }

    if (analysisModelEdit->text().trimmed().isEmpty() || testImageEdit->text().trimmed().isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择模型和待检测图片/文件夹。");
        return;
    }

    const QStringList sourcePaths = resolveInferenceSources();
    if (sourcePaths.isEmpty()) {
        QMessageBox::warning(this, "提示", "没有找到可推理的图片。请选择单张图片或包含图片的文件夹。");
        return;
    }

    const int inferenceModeIndex = analysisModeComboBox ? analysisModeComboBox->currentIndex() : 0;
    const bool useOnnxModel = inferenceModeIndex == 2;
    const bool useFp16Model = inferenceModeIndex == 1;
    const QString modelText = analysisModelEdit->text().trimmed();
    if (!useOnnxModel && modelText.endsWith(".onnx", Qt::CaseInsensitive)) {
        QMessageBox::warning(this, "提示", useFp16Model ? "当前模式应选择量化后的 FP16 .pt 模型。" : "当前模式应选择训练后的 .pt 模型。");
        return;
    }
    if (useOnnxModel && !modelText.endsWith(".onnx", Qt::CaseInsensitive)) {
        QMessageBox::warning(this, "提示", "当前模式应选择量化后的 .onnx 模型。");
        return;
    }
    if (!useOnnxModel && !modelText.endsWith(".pt", Qt::CaseInsensitive)) {
        QMessageBox::warning(this, "提示", useFp16Model ? "FP16 推理模式应选择 .pt 或 .torchscript.pt 模型。" : "PT 推理模式应选择 .pt 或 .torchscript.pt 模型。");
        return;
    }

    inferenceSourcePaths = sourcePaths;
    inferenceOutputPaths.clear();
    inferenceDetectionsList.clear();
    inferenceElapsedTimes.clear();
    currentInferenceBatchMode = sourcePaths.size() > 1 || QFileInfo(testImageEdit->text().trimmed()).isDir();
    currentInferenceIndex = sourcePaths.isEmpty() ? -1 : 0;
    updateInferenceNavigationButtons();

    inferResultTable->setRowCount(0);
    inferLogEdit->clear();
    inferStdoutBuffer.clear();
    inferStderrBuffer.clear();
    setAnalysisResultPixmap(QPixmap());
    resultImageLabel->setText(currentInferenceBatchMode ? "正在批量推理，请稍候..." : "正在执行推理，请稍候...");
    resultImageLabel->setPixmap(QPixmap());

    const QString modelPath = pythonQuotedPath(modelText);
    QStringList pythonImageEntries;
    for (const QString &sourcePath : sourcePaths) {
        pythonImageEntries << "r'" + pythonQuotedPath(sourcePath) + "'";
    }
    const QString deviceName = useOnnxModel ? "cpu" : "auto";
    const QString modeName = useOnnxModel ? "onnx_quantized" : (useFp16Model ? "fp16_quantized" : "python_pt");
    const QString script =
        "import json\n"
        "from desktop_backend import create_detector, save_rendered_inference\n"
        "model_path = r'" + modelPath + "'\n"
                      "image_paths = [" + pythonImageEntries.join(", ") + "]\n"
                                          "detector = create_detector(model_path, device='" + deviceName + "', conf=0.25, iou=0.45)\n"
                       "results = []\n"
                       "for image_path in image_paths:\n"
                       "    rendered, detections, elapsed_ms = detector.predict(image_path)\n"
                       "    output_path = save_rendered_inference(image_path, rendered, model_path)\n"
                       "    results.append({\n"
                       "        'source_path': str(image_path),\n"
                       "        'output_path': str(output_path),\n"
                       "        'elapsed_ms': float(elapsed_ms),\n"
                       "        'detections': [\n"
                       "            {\n"
                       "                'class_name': det.class_name,\n"
                       "                'confidence': float(det.confidence),\n"
                       "                'bbox': list(det.bbox)\n"
                       "            }\n"
                       "            for det in detections\n"
                       "        ]\n"
                       "    })\n"
                       "payload = {\n"
                       "    'mode': '" + modeName + "',\n"
                     "    'source_type': 'folder' if len(image_paths) > 1 else 'image',\n"
                     "    'results': results\n"
                     "}\n"
                     "print('QT_RESULT_JSON=' + json.dumps(payload, ensure_ascii=False))\n";

    QStringList args;
    args << "-c" << script;
    inferProcess->setWorkingDirectory(workspaceRootEdit->text().trimmed());
    inferProcess->start(pythonPathEdit->text().trimmed(), args);
    if (inferBtn) {
        inferBtn->setEnabled(false);
        inferBtn->setText(currentInferenceBatchMode ? "批量推理中..." : "推理中...");
    }
    if (prevInferenceBtn) prevInferenceBtn->setEnabled(false);
    if (nextInferenceBtn) nextInferenceBtn->setEnabled(false);
    const QString inferModeLog = useOnnxModel
                                     ? ">>> 已启动量化后 ONNX 模型推理..."
                                     : (useFp16Model ? ">>> 已启动量化后 FP16 模型推理..." : ">>> 已启动训练后 PT 模型推理...");
    appendLog(inferLogEdit, inferModeLog);
    appendLog(inferLogEdit, QString(">>> 本次待检测图片数量: %1").arg(sourcePaths.size()));
}

void MainWindow::readInferLogs() {
    const QString stdoutText = QString::fromLocal8Bit(inferProcess->readAllStandardOutput());
    const QString stderrText = QString::fromLocal8Bit(inferProcess->readAllStandardError());
    inferStdoutBuffer += stdoutText;
    inferStderrBuffer += stderrText;
    appendLog(inferLogEdit, stdoutText);
    appendLog(inferLogEdit, stderrText);
}

void MainWindow::onInferenceFinished(int exitCode, QProcess::ExitStatus) {
    if (inferBtn) {
        inferBtn->setEnabled(true);
        inferBtn->setText("开始推理");
    }

    if (exitCode != 0) {
        resultImageLabel->setText("推理失败，请查看下方日志。");
        updateInferenceNavigationButtons();
        showStatusMessage("推理失败。");
        return;
    }

    QString jsonLine;
    const QStringList lines = inferStdoutBuffer.split(QRegularExpression("[\r\n]+"), Qt::SkipEmptyParts);
    for (const QString &line : lines) {
        if (line.startsWith("QT_RESULT_JSON=")) {
            jsonLine = line.mid(QString("QT_RESULT_JSON=").size());
            break;
        }
    }

    if (jsonLine.isEmpty()) {
        resultImageLabel->setText("推理已结束，但未解析到结构化结果。");
        updateInferenceNavigationButtons();
        showStatusMessage("推理结束，但结果解析失败。");
        return;
    }

    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(jsonLine.toUtf8(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        resultImageLabel->setText("结果 JSON 解析失败。");
        updateInferenceNavigationButtons();
        showStatusMessage("推理结果解析失败。");
        return;
    }

    const QJsonObject object = document.object();
    QJsonArray results = object.value("results").toArray();
    if (results.isEmpty() && object.contains("output_path")) {
        QJsonObject legacy;
        legacy.insert("source_path", testImageEdit->text().trimmed());
        legacy.insert("output_path", object.value("output_path"));
        legacy.insert("elapsed_ms", object.value("elapsed_ms"));
        legacy.insert("detections", object.value("detections"));
        results.append(legacy);
    }

    inferenceSourcePaths.clear();
    inferenceOutputPaths.clear();
    inferenceDetectionsList.clear();
    inferenceElapsedTimes.clear();

    const QStringList fallbackSources = resolveInferenceSources();
    int totalDetections = 0;
    double totalElapsedMs = 0.0;
    for (int index = 0; index < results.size(); ++index) {
        const QJsonObject item = results.at(index).toObject();
        QString sourcePath = item.value("source_path").toString();
        if (sourcePath.isEmpty() && index < fallbackSources.size()) {
            sourcePath = fallbackSources.at(index);
        }
        const QString outputPath = item.value("output_path").toString();
        const double elapsedMs = item.value("elapsed_ms").toDouble();
        const QJsonArray detections = item.value("detections").toArray();

        inferenceSourcePaths << sourcePath;
        inferenceOutputPaths << outputPath;
        inferenceDetectionsList << detections;
        inferenceElapsedTimes << elapsedMs;
        totalDetections += detections.size();
        totalElapsedMs += elapsedMs;

        const QString itemJson = QString::fromUtf8(QJsonDocument(item).toJson(QJsonDocument::Compact));
        saveInferenceRecord(itemJson, detections.size(), elapsedMs, outputPath, sourcePath);
    }

    if (inferenceSourcePaths.isEmpty()) {
        resultImageLabel->setText("推理已结束，但没有返回图片结果。");
        updateInferenceNavigationButtons();
        showStatusMessage("推理结束，但没有可显示的结果。");
        return;
    }

    currentInferenceBatchMode = inferenceSourcePaths.size() > 1;
    displayInferenceResultAt(0);

    appendLog(inferLogEdit, QString(">>> 推理完成，共处理 %1 张图片，检测到 %2 个目标，总耗时 %3 ms。")
                                .arg(inferenceSourcePaths.size())
                                .arg(totalDetections)
                                .arg(totalElapsedMs, 0, 'f', 2));
    refreshInferenceHistory();
    showStatusMessage(currentInferenceBatchMode ? "批量推理完成，可点击上一张/下一张查看结果。" : "推理完成，结果已写入数据库。");
}

void MainWindow::showPreviousInferenceResult() {
    if (currentInferenceIndex > 0) {
        displayInferenceResultAt(currentInferenceIndex - 1);
    }
}

void MainWindow::showNextInferenceResult() {
    if (currentInferenceIndex >= 0 && currentInferenceIndex < inferenceSourcePaths.size() - 1) {
        displayInferenceResultAt(currentInferenceIndex + 1);
    }
}

void MainWindow::zoomInferenceIn() {
    analysisZoomFactor *= 1.15;
    updateAnalysisPreview();
}

void MainWindow::zoomInferenceOut() {
    analysisZoomFactor = qMax(0.2, analysisZoomFactor / 1.15);
    updateAnalysisPreview();
}

void MainWindow::rotateInferenceLeft() {
    analysisRotation -= 90;
    updateAnalysisPreview();
}

void MainWindow::rotateInferenceRight() {
    analysisRotation += 90;
    updateAnalysisPreview();
}

void MainWindow::resetInferenceView() {
    analysisZoomFactor = 1.0;
    analysisRotation = 0;
    updateAnalysisPreview();
}

void MainWindow::openWorkspaceInExplorer() {
    QDesktopServices::openUrl(QUrl::fromLocalFile(workspaceRootEdit->text().trimmed()));
}

