-- Table de modélisation : une ligne par client, calculée dans DuckDB à partir des
-- trois tables brutes. :ref_date est la date d'observation (pas de fuite du futur).

WITH ev AS (
    SELECT
        client_id,
        COUNT(*) FILTER (WHERE type = 'appel_service_client')                               AS nb_appels_12m,
        COUNT(*) FILTER (WHERE type = 'reclamation')                                        AS nb_reclamations_12m,
        -- Moments de vie : signaux faibles récents (6 derniers mois)
        BOOL_OR(type = 'changement_adresse'       AND date >= $ref_date - INTERVAL 180 DAY)  AS demenagement_recent,
        BOOL_OR(type = 'nouvelle_immatriculation' AND date >= $ref_date - INTERVAL 180 DAY)  AS changement_vehicule_recent,
        BOOL_OR(type = 'naissance')                                                          AS naissance_12m,
        MAX(date) FILTER (WHERE type = 'appel_service_client')                              AS dernier_appel
    FROM evenements
    WHERE date < $ref_date
    GROUP BY client_id
),
vb AS (
    SELECT client_id, STRING_AGG(texte, ' ') AS verbatim
    FROM verbatims
    WHERE date < $ref_date
    GROUP BY client_id
)
SELECT
    c.*,
    COALESCE(ev.nb_appels_12m, 0)                    AS nb_appels_12m,
    COALESCE(ev.nb_reclamations_12m, 0)              AS nb_reclamations_12m,
    COALESCE(ev.demenagement_recent, FALSE)          AS demenagement_recent,
    COALESCE(ev.changement_vehicule_recent, FALSE)   AS changement_vehicule_recent,
    COALESCE(ev.naissance_12m, FALSE)                AS naissance_12m,
    COALESCE(DATE_DIFF('day', ev.dernier_appel, $ref_date), 999) AS jours_depuis_dernier_appel,
    c.prime_annuelle / c.nb_contrats                 AS prime_par_contrat,
    COALESCE(vb.verbatim, '')                        AS verbatim
FROM clients c
LEFT JOIN ev USING (client_id)
LEFT JOIN vb USING (client_id)
ORDER BY client_id
