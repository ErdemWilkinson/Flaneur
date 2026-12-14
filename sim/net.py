"""Politika agi. w: genislik carpani (budama/karsilastirma icin), aux: elle eklenen basari-olasiligi head'i."""
import tensorflow as tf


def build(E, w=1.0, aux=False):
    L = tf.keras.layers
    c = lambda n: max(4, int(round(n * w)))
    loc = tf.keras.Input((E.P, E.P, 4))
    glo = tf.keras.Input((E.G, E.G, 1))
    vec = tf.keras.Input((E.NVEC,))
    a = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="l_c1")(loc)
    a = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="l_c2")(a)
    a = L.Dense(c(64), activation="relu", name="l_d")(L.Flatten()(a))
    g = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="g_c1")(glo)
    g = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="g_c2")(g)
    g = L.Dense(c(32), activation="relu", name="g_d")(L.Flatten()(g))
    v = L.Dense(c(32), activation="relu", name="v_d")(vec)
    h = L.Concatenate()([a, g, v])
    h = L.Dense(c(128), activation="relu", name="h1")(h)
    h = L.Dense(c(64), activation="relu", name="h2")(h)
    outs = [L.Dense(E.N_ACT, name="logits")(h), L.Dense(1, name="value")(h)]
    if aux:
        outs.append(L.Dense(1, name="p_find")(h))
    return tf.keras.Model([loc, glo, vec], outs)


def build_asym(E, w=1.0, aux=False, npriv=8, film=False):
    """Asymmetric Actor-Critic:
    - Actor sees ONLY real drone obs [loc, glo, vec] -> deploys identically at 21-65 KB int8!
    - Optional FiLM (film=True): vec modulates local/global CNN channels via scale+shift (100% TFLM int8 safe).
    - Critic sees [loc, glo, vec, priv] during training for low-variance GAE advantages -> discarded at deploy!
    """
    L = tf.keras.layers
    c = lambda n: max(4, int(round(n * w)))

    # Actor
    loc = tf.keras.Input((E.P, E.P, 4), name="loc")
    glo = tf.keras.Input((E.G, E.G, 1), name="glo")
    vec = tf.keras.Input((E.NVEC,), name="vec")
    v = L.Dense(c(32), activation="relu", name="v_d")(vec)

    a = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="l_c1")(loc)
    a = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="l_c2")(a)
    if film:
        ag = L.Reshape((1, 1, c(16)))(L.Dense(c(16), activation="sigmoid", name="l_film_g")(v))
        ab = L.Reshape((1, 1, c(16)))(L.Dense(c(16), name="l_film_b")(v))
        a = L.Add(name="l_film_add")([L.Multiply(name="l_film_mul")([a, ag]), ab])
    a = L.Dense(c(64), activation="relu", name="l_d")(L.Flatten()(a))

    g = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="g_c1")(glo)
    g = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="g_c2")(g)
    if film:
        gg = L.Reshape((1, 1, c(8)))(L.Dense(c(8), activation="sigmoid", name="g_film_g")(v))
        gb = L.Reshape((1, 1, c(8)))(L.Dense(c(8), name="g_film_b")(v))
        g = L.Add(name="g_film_add")([L.Multiply(name="g_film_mul")([g, gg]), gb])
    g = L.Dense(c(32), activation="relu", name="g_d")(L.Flatten()(g))

    h = L.Concatenate()([a, g, v])
    h = L.Dense(c(128), activation="relu", name="h1")(h)
    h = L.Dense(c(64), activation="relu", name="h2")(h)
    # Keep a dummy value head on actor OR separate critic: keeping exact outputs [logits, value_stub] or separate
    # For clean deploy + zero overhead, actor outputs [logits] (+ [p_find] if aux)
    a_outs = [L.Dense(E.N_ACT, name="logits")(h)]
    if aux:
        a_outs.append(L.Dense(1, name="p_find")(h))
    actor = tf.keras.Model([loc, glo, vec], a_outs, name="flaneur_actor")

    # Privileged Critic (training-only)
    cloc = tf.keras.Input((E.P, E.P, 4), name="c_loc")
    cglo = tf.keras.Input((E.G, E.G, 1), name="c_glo")
    cvec = tf.keras.Input((E.NVEC,), name="c_vec")
    priv = tf.keras.Input((npriv,), name="priv")
    ca = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="cl_c1")(cloc)
    ca = L.Conv2D(c(16), 3, strides=2, padding="same", activation="relu", name="cl_c2")(ca)
    ca = L.Dense(c(64), activation="relu", name="cl_d")(L.Flatten()(ca))
    cg = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="cg_c1")(cglo)
    cg = L.Conv2D(c(8), 3, strides=2, padding="same", activation="relu", name="cg_c2")(cg)
    cg = L.Dense(c(32), activation="relu", name="cg_d")(L.Flatten()(cg))
    cv = L.Dense(c(32), activation="relu", name="cv_d")(cvec)
    cp = L.Dense(64, activation="relu", name="cp_d")(priv)
    ch = L.Concatenate()([ca, cg, cv, cp])
    ch = L.Dense(128, activation="relu", name="ch1")(ch)
    ch = L.Dense(64, activation="relu", name="ch2")(ch)
    cval = L.Dense(1, name="value")(ch)
    critic = tf.keras.Model([cloc, cglo, cvec, priv], cval, name="flaneur_critic")
    return actor, critic
