#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QComboBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QJsonArray>
#include <QLabel>
#include <QLineEdit>
#include <QList>
#include <QListWidget>
#include <QMainWindow>
#include <QPixmap>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QSqlDatabase>
#include <QStringList>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextEdit>
#include <QVector>

#include "drawlabel.h"

class QListWidgetItem;

struct TrainingMetrics {
    double precision = -1.0;
    double recall = -1.0;
    double map50 = -1.0;
    double map95 = -1.0;
};

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

private slots:
    void onOpenFolderClicked();
    void onSelectLabelDirClicked();
    void onSelectYamlClicked();
    void onImageSelected(QListWidgetItem *item);
    void onBoxDrawn(int classId, QRect rect);
    void onAnnotationBoxesChanged();
    void onAnnotationSelectionChanged(int index);
    void onBoxListSelectionChanged();
    void onSaveAnnotationClicked();
    void onClearBoxesClicked();
    void onDeleteSelectedBoxClicked();
    void onApplyCurrentClassToSelectedBox();
    void onApplyBoxGeometryClicked();
    void onUndoAnnotationClicked();
    void onRedoAnnotationClicked();
    void onAddClassClicked();
    void onRenameClassClicked();
    void onDeleteClassClicked();

    void onSelectWorkspaceClicked();
    void onSelectPythonClicked();
    void onSelectDatasetClicked();
    void onSelectTrainSetClicked();
    void onSelectValSetClicked();
    void onStartTrainingClicked();
    void readTrainLogs();
    void onTrainFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void onSelectQuantModelClicked();
    void onSelectAnalysisModelClicked();
    void onSelectTestImageClicked();
    void onSelectTestFolderClicked();
    void onStartFp16Clicked();
    void onStartOnnxClicked();
    void readQuantizeLogs();
    void onQuantizeFinished(int exitCode, QProcess::ExitStatus exitStatus);
    void onInferenceModeChanged(int index);
    void onStartInferenceClicked();
    void readInferLogs();
    void onInferenceFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void showPreviousInferenceResult();
    void showNextInferenceResult();

    void zoomInferenceIn();
    void zoomInferenceOut();
    void rotateInferenceLeft();
    void rotateInferenceRight();
    void resetInferenceView();
    void openWorkspaceInExplorer();

private:
    void setupUI();
    void setupMenusAndToolbars();
    void setupAnnotationTab(QWidget *tab);
    void setupTrainingTab(QWidget *tab);
    void setupQuantizeTab(QWidget *tab);
    void setupAnalysisTab(QWidget *tab);

    QString defaultWorkspaceRoot() const;
    QString defaultPythonExecutable() const;
    QString defaultDatasetYaml() const;
    QString defaultImageDir() const;
    QString defaultLabelDir() const;
    QString defaultWeightsPath() const;
    QString currentBestWeightsPath() const;
    QString pythonQuotedPath(const QString &path) const;

    void loadDefaults();
    void populateImageList();
    void loadCurrentImageAndAnnotations();
    void loadClassNamesFromYaml();
    bool saveClassNamesToYaml();
    void loadTrainValFromYaml();
    bool saveTrainValToYaml();
    void refreshClassWidgets();
    void refreshAnnotationList();
    void refreshBoxEditorFromSelection();
    void refreshDatasetStats();
    void loadTrainingArtifacts();
    TrainingMetrics parseTrainingMetrics(const QString &resultsPath) const;
    QVector<double> parseMetricSeries(const QString &resultsPath, int columnFromEnd) const;
    QVector<double> parsePrecisionSeries(const QString &resultsPath) const;
    QVector<double> parseRecallSeries(const QString &resultsPath) const;
    QPixmap buildMetricChart(const QVector<double> &precisionValues, const QVector<double> &recallValues, const QSize &size) const;
    void setTrainMetricLabels(const TrainingMetrics &metrics);
    void resetAnnotationHistory(const QList<BoundingBox> &boxes);
    void pushAnnotationSnapshot(const QList<BoundingBox> &boxes);
    void applyAnnotationSnapshot(const QList<BoundingBox> &boxes);
    void updateAnnotationHistoryButtons();

    void initDatabase();
    void refreshTrainingHistory();
    void refreshInferenceHistory();
    void saveTrainingRecord(const QString &status, const TrainingMetrics &metrics);
    void saveInferenceRecord(const QString &detailsJson, int detectionCount, double elapsedMs, const QString &outputPath, const QString &sourcePath = QString());

    QStringList collectImagesFromFolder(const QString &folderPath) const;
    QStringList resolveInferenceSources() const;
    void displayInferenceResultAt(int index);
    void updateInferenceNavigationButtons();

    void setAnalysisSourcePixmap(const QPixmap &pixmap);
    void setAnalysisResultPixmap(const QPixmap &pixmap);
    void updateAnalysisPreview();
    void showStatusMessage(const QString &message);
    void appendLog(QTextEdit *edit, const QString &text);

    QTabWidget *tabWidget = nullptr;

    QLineEdit *annotationYamlEdit = nullptr;
    QLineEdit *annotationImageDirEdit = nullptr;
    QLineEdit *annotationLabelDirEdit = nullptr;
    QLabel *annotationStatsLabel = nullptr;
    QListWidget *imageListWidget = nullptr;
    DrawLabel *drawLabel = nullptr;
    QComboBox *classComboBox = nullptr;
    QListWidget *boxListWidget = nullptr;
    QSpinBox *boxXSpin = nullptr;
    QSpinBox *boxYSpin = nullptr;
    QSpinBox *boxWSpin = nullptr;
    QSpinBox *boxHSpin = nullptr;
    QPushButton *annotationUndoBtn = nullptr;
    QPushButton *annotationRedoBtn = nullptr;
    QString currentImagePath;
    QString currentFolder;
    QStringList classNames;
    QList<QList<BoundingBox>> annotationUndoStack;
    QList<QList<BoundingBox>> annotationRedoStack;
    QList<BoundingBox> currentAnnotationSnapshot;
    bool annotationHistoryLocked = false;

    QLineEdit *workspaceRootEdit = nullptr;
    QLineEdit *pythonPathEdit = nullptr;
    QProcess *trainProcess = nullptr;
    QLineEdit *datasetPathEdit = nullptr;
    QLineEdit *trainSetEdit = nullptr;
    QLineEdit *valSetEdit = nullptr;
    QSpinBox *epochSpin = nullptr;
    QSpinBox *batchSpin = nullptr;
    QDoubleSpinBox *lrSpin = nullptr;
    QTextEdit *trainLogEdit = nullptr;
    QPushButton *startTrainBtn = nullptr;
    QProgressBar *trainProgressBar = nullptr;
    QLabel *trainProgressLabel = nullptr;
    QLabel *accuracyValueLabel = nullptr;
    QLabel *recallValueLabel = nullptr;
    QLabel *trainPlotLabel = nullptr;
    QLabel *bestModelLabel = nullptr;
    QTableWidget *trainHistoryTable = nullptr;
    QString currentTrainLogDir;
    QString currentTrainStartTime;
    QString currentTrainRunName;

    QProcess *quantizeProcess = nullptr;
    QProcess *inferProcess = nullptr;
    QLineEdit *quantModelEdit = nullptr;
    QComboBox *quantTypeComboBox = nullptr;
    QComboBox *quantRouteComboBox = nullptr;
    QLineEdit *analysisModelEdit = nullptr;
    QComboBox *analysisModeComboBox = nullptr;
    QLineEdit *testImageEdit = nullptr;
    QTextEdit *quantizeLogEdit = nullptr;
    QTextEdit *inferLogEdit = nullptr;
    QPushButton *prevInferenceBtn = nullptr;
    QPushButton *nextInferenceBtn = nullptr;
    QLabel *inferenceIndexLabel = nullptr;
    QPushButton *fp16Btn = nullptr;
    QPushButton *onnxBtn = nullptr;
    QPushButton *inferBtn = nullptr;
    QLabel *sourceImageLabel = nullptr;
    QLabel *resultImageLabel = nullptr;
    QScrollArea *sourceImageScrollArea = nullptr;
    QScrollArea *resultImageScrollArea = nullptr;
    QTableWidget *inferResultTable = nullptr;
    QTableWidget *inferHistoryTable = nullptr;
    QString testImagePath;
    QStringList inferenceSourcePaths;
    QStringList inferenceOutputPaths;
    QList<QJsonArray> inferenceDetectionsList;
    QVector<double> inferenceElapsedTimes;
    int currentInferenceIndex = -1;
    bool currentInferenceBatchMode = false;
    QString currentQuantizeMode;
    QString currentQuantizeOutputPath;
    QString inferStdoutBuffer;
    QString inferStderrBuffer;
    QPixmap currentSourcePixmap;
    QPixmap currentResultPixmap;
    double analysisZoomFactor = 1.0;
    int analysisRotation = 0;

    QSqlDatabase database;
};

#endif // MAINWINDOW_H
