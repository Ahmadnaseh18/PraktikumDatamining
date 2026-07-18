import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def decision_tree_model(df, target):
    """
    Melatih Decision Tree dan menampilkan evaluasinya.

    Catatan: df yang masuk ke sini diasumsikan SUDAH melalui
    preprocess_data() di app.py. Jangan panggil preprocess_data()
    lagi di sini.

    Return:
        model           : model DecisionTreeClassifier yang sudah
                          dilatih (dipakai nanti untuk prediksi data
                          baru)
        feature_columns : daftar nama kolom fitur (urutannya harus
                          sama persis saat membuat prediksi baru)
    """

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = DecisionTreeClassifier(
        random_state=42
    )

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    acc = accuracy_score(y_test, prediction)

    st.subheader("Accuracy")

    st.metric(
        "Accuracy",
        f"{acc*100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    st.write(confusion_matrix(
        y_test,
        prediction
    ))

    st.subheader("Classification Report")

    st.text(classification_report(
        y_test,
        prediction
    ))

    return model, list(X.columns)