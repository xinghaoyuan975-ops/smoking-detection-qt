#include "drawlabel.h"

DrawLabel::DrawLabel(QWidget *parent) : QLabel(parent) {
    setMouseTracking(true);
    setAlignment(Qt::AlignTop | Qt::AlignLeft);
    setStyleSheet("background:#202734;");
}

void DrawLabel::setImagePixmap(const QPixmap &pixmap) {
    originalPixmap = pixmap;
    setPixmap(pixmap);
    resize(pixmap.size());
    clearBoxes();
}

void DrawLabel::setBoxes(const QList<BoundingBox> &newBoxes) {
    boxes = newBoxes;
    selectedBox = boxes.isEmpty() ? -1 : 0;
    update();
    emit selectedBoxChanged(selectedBox);
}

QList<BoundingBox> DrawLabel::getBoxes() const {
    return boxes;
}

void DrawLabel::clearBoxes() {
    boxes.clear();
    selectedBox = -1;
    update();
    emit boxesChanged();
    emit selectedBoxChanged(selectedBox);
}

void DrawLabel::addBox(int classId, const QRect &rect) {
    boxes.append({classId, clampRect(rect.normalized())});
    selectedBox = boxes.size() - 1;
    update();
    emit boxesChanged();
    emit selectedBoxChanged(selectedBox);
}

void DrawLabel::deleteSelectedBox() {
    if (selectedBox < 0 || selectedBox >= boxes.size()) {
        return;
    }
    boxes.removeAt(selectedBox);
    if (boxes.isEmpty()) {
        selectedBox = -1;
    } else if (selectedBox >= boxes.size()) {
        selectedBox = boxes.size() - 1;
    }
    update();
    emit boxesChanged();
    emit selectedBoxChanged(selectedBox);
}

void DrawLabel::setSelectedIndex(int index) {
    if (index < -1 || index >= boxes.size()) {
        return;
    }
    selectedBox = index;
    update();
    emit selectedBoxChanged(selectedBox);
}

int DrawLabel::selectedIndex() const {
    return selectedBox;
}

void DrawLabel::updateSelectedClass(int classId) {
    if (selectedBox < 0 || selectedBox >= boxes.size()) {
        return;
    }
    boxes[selectedBox].classId = classId;
    update();
    emit boxesChanged();
}

void DrawLabel::updateSelectedRect(const QRect &rect) {
    if (selectedBox < 0 || selectedBox >= boxes.size()) {
        return;
    }
    QRect normalized = clampRect(rect.normalized());
    if (normalized.width() <= 1 || normalized.height() <= 1) {
        return;
    }
    boxes[selectedBox].rect = normalized;
    update();
    emit boxesChanged();
}

int DrawLabel::hitTest(const QPoint &pos) const {
    for (int index = boxes.size() - 1; index >= 0; --index) {
        if (boxes[index].rect.contains(pos)) {
            return index;
        }
    }
    return -1;
}

QRect DrawLabel::clampRect(const QRect &rect) const {
    QRect bounds(QPoint(0, 0), size());
    QRect normalized = rect.normalized();
    normalized.setLeft(qMax(bounds.left(), normalized.left()));
    normalized.setTop(qMax(bounds.top(), normalized.top()));
    normalized.setRight(qMin(bounds.right(), normalized.right()));
    normalized.setBottom(qMin(bounds.bottom(), normalized.bottom()));
    return normalized;
}

void DrawLabel::mousePressEvent(QMouseEvent *event) {
    if (originalPixmap.isNull()) {
        QLabel::mousePressEvent(event);
        return;
    }

    if (event->button() == Qt::LeftButton) {
        const int hitIndex = hitTest(event->pos());
        if (hitIndex >= 0) {
            selectedBox = hitIndex;
            isDragging = true;
            dragOffset = event->pos() - boxes[selectedBox].rect.topLeft();
            emit selectedBoxChanged(selectedBox);
        } else {
            selectedBox = -1;
            emit selectedBoxChanged(selectedBox);
            isDrawing = true;
            startPoint = event->pos();
            endPoint = startPoint;
        }
        update();
    }
}

void DrawLabel::mouseMoveEvent(QMouseEvent *event) {
    if (isDrawing) {
        endPoint = event->pos();
        update();
        return;
    }

    if (isDragging && selectedBox >= 0 && selectedBox < boxes.size()) {
        const QSize boxSize = boxes[selectedBox].rect.size();
        QPoint topLeft = event->pos() - dragOffset;
        topLeft.setX(qBound(0, topLeft.x(), width() - boxSize.width()));
        topLeft.setY(qBound(0, topLeft.y(), height() - boxSize.height()));
        boxes[selectedBox].rect = QRect(topLeft, boxSize);
        update();
        emit boxesChanged();
    }
}

void DrawLabel::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && isDrawing) {
        isDrawing = false;
        endPoint = event->pos();
        QRect rect = clampRect(QRect(startPoint, endPoint).normalized());
        if (rect.width() > 5 && rect.height() > 5) {
            boxes.append({currentClassId, rect});
            selectedBox = boxes.size() - 1;
            emit boxDrawn(currentClassId, rect);
            emit boxesChanged();
            emit selectedBoxChanged(selectedBox);
        }
        update();
    }

    if (event->button() == Qt::LeftButton && isDragging) {
        isDragging = false;
        emit boxesChanged();
    }
}

void DrawLabel::paintEvent(QPaintEvent *event) {
    QLabel::paintEvent(event);

    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);

    for (int index = 0; index < boxes.size(); ++index) {
        const BoundingBox &box = boxes[index];
        const bool isSelected = index == selectedBox;
        QPen pen(isSelected ? QColor("#f97316") : QColor("#38bdf8"));
        pen.setWidth(isSelected ? 3 : 2);
        painter.setPen(pen);
        painter.drawRect(box.rect);

        QRect labelRect(box.rect.topLeft() + QPoint(0, -22), QSize(130, 20));
        painter.fillRect(labelRect, pen.color());
        painter.setPen(Qt::white);
        painter.drawText(labelRect.adjusted(6, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft,
                         QString("Class %1").arg(box.classId));
    }

    if (isDrawing) {
        QPen drawingPen(QColor("#22c55e"));
        drawingPen.setWidth(2);
        drawingPen.setStyle(Qt::DashLine);
        painter.setPen(drawingPen);
        painter.drawRect(QRect(startPoint, endPoint).normalized());
    }
}
