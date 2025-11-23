import numpy as np
import mysql.connector
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib  # vamos usar em vários pontos

# ========================================
# 1. CONEXÃO E EXTRAÇÃO DE DADOS
# ========================================

def conectar_db():
    """Conecta ao banco MySQL"""
    return mysql.connector.connect(
        host="localhost",
        database="escala360",
        user="root",
        password="mali2501",
        charset='utf8mb4',
        collation='utf8mb4_unicode_ci'
    )

def extrair_features():
    """Extrai features do banco de dados"""
    conn = conectar_db()
    
    # Query para extrair histórico de substituições com features (MySQL)
    query = """
    SELECT 
        s.id,
        s.id_profissional_substituto,
        e.id_plantao,
        p.cargo,
        pl.id_funcao,
        pl.id_local,
        HOUR(pl.hora_inicio) as hora_inicio,
        TIMESTAMPDIFF(HOUR, pl.hora_inicio, pl.hora_fim) as duracao,
        DAYOFWEEK(pl.data) - 1 as dia_semana,
        CASE WHEN s.status = 'aprovado' THEN 1 ELSE 0 END as label,
        -- Carga horária do profissional na semana
        (SELECT COALESCE(SUM(TIMESTAMPDIFF(HOUR, p2.hora_inicio, p2.hora_fim)), 0)
         FROM escalas e2 
         JOIN plantoes p2 ON p2.id = e2.id_plantao
         WHERE e2.id_profissional = s.id_profissional_substituto
           AND p2.data BETWEEN DATE_SUB(pl.data, INTERVAL 7 DAY) AND pl.data
           AND e2.status = 'ativo') as carga_horaria_semanal,
        -- Número de substituições realizadas
        (SELECT COUNT(*) 
         FROM substituicoes s2 
         WHERE s2.id_profissional_substituto = s.id_profissional_substituto
           AND s2.data_solicitacao >= DATE_SUB(s.data_solicitacao, INTERVAL 30 DAY)) as num_substituicoes,
        -- Taxa de sucesso
        (SELECT COALESCE(AVG(CASE WHEN s3.status = 'aprovado' THEN 1.0 ELSE 0.0 END), 0.5)
         FROM substituicoes s3
         WHERE s3.id_profissional_substituto = s.id_profissional_substituto
           AND s3.data_solicitacao < s.data_solicitacao) as taxa_sucesso
    FROM substituicoes s
    JOIN escalas e ON e.id = s.id_escala_original
    JOIN plantoes pl ON pl.id = e.id_plantao
    JOIN profissionais p ON p.id = s.id_profissional_substituto
    WHERE s.data_solicitacao >= DATE_SUB(NOW(), INTERVAL 6 MONTH)
    """
    
    df = pd.read_sql(query, conn)
    conn.close()
    return df

# ========================================
# 2. PREPARAÇÃO DOS DADOS
# ========================================

def preparar_dados(df):
    """Prepara features e labels para treinamento"""
    
    # Encodings categóricos simples
    df['cargo_encoded'] = pd.Categorical(df['cargo']).codes
    df['funcao_encoded'] = df['id_funcao']
    df['local_encoded'] = df['id_local']
    
    # One-hot encoding para dia da semana
    dia_semana_dummies = pd.get_dummies(df['dia_semana'], prefix='dia')
    
    # Features numéricas
    features_numericas = [
        'carga_horaria_semanal',
        'num_substituicoes',
        'taxa_sucesso',
        'hora_inicio',
        'duracao',
        'cargo_encoded',
        'funcao_encoded',
        'local_encoded'
    ]
    
    X = pd.concat([df[features_numericas], dia_semana_dummies], axis=1)
    y = df['label']
    
    # Salvar as colunas para usar na inferência
    feature_columns = X.columns.tolist()
    
    # Normalização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    return (X_train, X_test, y_train, y_test), scaler, feature_columns

# ========================================
# 3. CONSTRUÇÃO DO MODELO
# ========================================

def criar_modelo(input_dim):
    """Cria a arquitetura da rede neural"""
    
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.AUC(name='auc'), 
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall')
        ]
    )
    
    return model

# ========================================
# 4. TREINAMENTO
# ========================================

def treinar_modelo():
    """Pipeline completo de treinamento"""
    
    print("📊 Extraindo dados...")
    df = extrair_features()
    
    print(f"✅ {len(df)} registros extraídos")
    print(f"   Positivos: {df['label'].sum()} | Negativos: {len(df) - df['label'].sum()}")
    
    print("\n🔧 Preparando features...")
    (X_train, X_test, y_train, y_test), scaler, feature_columns = preparar_dados(df)
    
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    
    print("\n🏗️  Construindo modelo...")
    model = criar_modelo(X_train.shape[1])
    model.summary()
    
    print("\n🚀 Treinando...")
    
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )
    
    print("\n📈 Avaliação final:")
    results = model.evaluate(X_test, y_test, verbose=0)
    print(f"   Loss: {results[0]:.4f}")
    print(f"   Accuracy: {results[1]:.4f}")
    print(f"   AUC: {results[2]:.4f}")
    print(f"   Precision: {results[3]:.4f}")
    print(f"   Recall: {results[4]:.4f}")
    
    # Salvar modelo, scaler e colunas
    model.save('modelo_recomendacao_substitutos.h5')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(feature_columns, 'feature_columns.pkl')
    
    print("\n💾 Modelo salvo: modelo_recomendacao_substitutos.h5")
    print("💾 Scaler salvo: scaler.pkl")
    print("💾 Colunas de features salvas: feature_columns.pkl")
    
    return model, scaler, history

# ========================================
# 5. INFERÊNCIA - SUGERIR SUBSTITUTOS
# ========================================

def sugerir_substitutos(id_plantao, top_k=3):
    """
    Sugere os top_k melhores substitutos para um plantão
    """
    # Carregar modelo, scaler e colunas
    model = keras.models.load_model('modelo_recomendacao_substitutos.h5')
    scaler = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    
    conn = conectar_db()
    
    # Query para buscar candidatos disponíveis (MySQL)
    query = f"""
    SELECT DISTINCT
        p.id,
        p.nome,
        p.cargo,
        pl.id_funcao,
        pl.id_local,
        HOUR(pl.hora_inicio) AS hora_inicio,
        TIMESTAMPDIFF(HOUR, pl.hora_inicio, pl.hora_fim) AS duracao,
        DAYOFWEEK(pl.data) - 1 AS dia_semana,
        -- Carga horária atual (últimos 7 dias até hoje)
        (SELECT COALESCE(SUM(TIMESTAMPDIFF(HOUR, p2.hora_inicio, p2.hora_fim)), 0)
         FROM escalas e2 
         JOIN plantoes p2 ON p2.id = e2.id_plantao
         WHERE e2.id_profissional = p.id
           AND p2.data BETWEEN DATE_SUB(CURDATE(), INTERVAL 7 DAY) AND CURDATE()
           AND e2.status = 'ativo') AS carga_horaria_semanal,
        -- Substituições recentes (últimos 30 dias)
        (SELECT COUNT(*) 
         FROM substituicoes s 
         WHERE s.id_profissional_substituto = p.id
           AND s.data_solicitacao >= DATE_SUB(NOW(), INTERVAL 30 DAY)) AS num_substituicoes,
        -- Taxa de sucesso histórica
        (SELECT COALESCE(AVG(CASE WHEN s.status = 'aprovado' THEN 1.0 ELSE 0.0 END), 0.5)
         FROM substituicoes s
         WHERE s.id_profissional_substituto = p.id) AS taxa_sucesso
    FROM profissionais p
    CROSS JOIN plantoes pl
    WHERE pl.id = {id_plantao}
      AND p.ativo = TRUE
      -- Não está alocado no mesmo horário
      AND NOT EXISTS (
          SELECT 1 
          FROM escalas e3
          JOIN plantoes pl3 ON pl3.id = e3.id_plantao
          WHERE e3.id_profissional = p.id
            AND pl3.data = pl.data
            AND pl3.hora_inicio < pl.hora_fim
            AND pl3.hora_fim > pl.hora_inicio
            AND e3.status = 'ativo'
      )
      -- Não ultrapassou carga máxima na semana do plantão
      AND (SELECT COALESCE(SUM(TIMESTAMPDIFF(HOUR, p2.hora_inicio, p2.hora_fim)), 0)
           FROM escalas e2 
           JOIN plantoes p2 ON p2.id = e2.id_plantao
           WHERE e2.id_profissional = p.id
             AND p2.data BETWEEN DATE_SUB(pl.data, INTERVAL 7 DAY) AND pl.data
             AND e2.status = 'ativo') < 40
    """
    
    candidatos = pd.read_sql(query, conn)
    conn.close()
    
    if len(candidatos) == 0:
        print("⚠️  Nenhum candidato disponível")
        return pd.DataFrame()
    
    # Preparar features
    candidatos['cargo_encoded'] = pd.Categorical(candidatos['cargo']).codes
    candidatos['funcao_encoded'] = candidatos['id_funcao']
    candidatos['local_encoded'] = candidatos['id_local']
    
    dia_semana_dummies = pd.get_dummies(candidatos['dia_semana'], prefix='dia')
    
    features_numericas = [
        'carga_horaria_semanal',
        'num_substituicoes',
        'taxa_sucesso',
        'hora_inicio',
        'duracao',
        'cargo_encoded',
        'funcao_encoded',
        'local_encoded'
    ]
    
    X = pd.concat([candidatos[features_numericas], dia_semana_dummies], axis=1)
    
    # Garantir MESMAS colunas que no treino
    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0  # coluna que não apareceu neste batch
    
    # Remover colunas extras e ordenar
    X = X[feature_columns]
    
    X_scaled = scaler.transform(X)
    
    # Predição
    scores = model.predict(X_scaled, verbose=0).flatten()
    candidatos['score_dl'] = scores
    
    # Combinar com regra de negócio (menor carga horária)
    candidatos['score_final'] = (
        0.7 * candidatos['score_dl'] + 
        0.3 * (1 - candidatos['carga_horaria_semanal'] / 40.0)
    )
    
    # Ranquear
    resultado = candidatos.nlargest(top_k, 'score_final')[
        ['id', 'nome', 'cargo', 'carga_horaria_semanal', 'score_dl', 'score_final']
    ]
    
    return resultado

# ========================================
# 6. EXEMPLO DE USO
# ========================================

if __name__ == "__main__":
    # 1) Treinar modelo (pode comentar depois de já treinado)
    treinar_modelo()
    
    # 2) Sugerir substitutos para plantão ID 5
    print("\n🔍 Sugerindo substitutos para plantão ID=5:")
    sugestoes = sugerir_substitutos(id_plantao=5, top_k=3)
    print(sugestoes)