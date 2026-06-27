#ifndef DRAWLABEL_H
#define DRAWLABEL_H

#include <QLabel>
#include <QList>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QPixmap>
#include <QRect>

struct BoundingBox {
    int classId = 0;
    QRect rect;
};

class DrawLabel : public QLabel {
    Q_OBJECT

public:
    explicit DrawLabel(QWidget *parent = nullptr);

    void setImagePixmap(const QPixmap &pixmap);
    void setBoxes(const QList<BoundingBox> &newBoxes);
    QList<BoundingBox> getBoxes() const;
    void clearBoxes();
    void addBox(int classId, const QRect &rect);
    void deleteSelectedBox();
    void setSelectedIndex(int index);
    int selectedIndex() const;
    void updateSelectedClass(int classId);
    void updateSelectedRect(const QRect &rect);

    int currentClassId = 0;

signals:
    void boxDrawn(int classId, QRect rect);
    void boxesChanged();
    void selectedBoxChanged(int index);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    int hitTest(const QPoint &pos) const;
    QRect clampRect(const QRect &rect) const;

    QPixmap originalPixmap;
    QPoint startPoint;
    QPoint endPoint;
    QPoint dragOffset;
    bool isDrawing = false;
    bool isDragging = false;
    int selectedBox = -1;
    QList<BoundingBox> boxes;
};

#endif // DRAWLABEL_H
