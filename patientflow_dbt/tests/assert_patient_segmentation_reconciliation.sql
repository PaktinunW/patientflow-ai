WITH fact_totals AS (

    SELECT
        COUNT(DISTINCT patient_id) AS total_patients,
        COUNT(*) AS total_appointments,
        SUM(no_show_flag) AS total_no_shows

    FROM {{ ref('fct_appointments') }}

),

mart_totals AS (

    SELECT
        COUNT(*) AS total_patients,
        SUM(total_appointments) AS total_appointments,
        SUM(total_no_shows) AS total_no_shows

    FROM {{ ref('mart_patient_segmentation') }}

)

SELECT
    f.total_patients AS fact_patients,
    m.total_patients AS mart_patients,
    f.total_appointments AS fact_appointments,
    m.total_appointments AS mart_appointments,
    f.total_no_shows AS fact_no_shows,
    m.total_no_shows AS mart_no_shows

FROM fact_totals f
CROSS JOIN mart_totals m

WHERE f.total_patients
      IS DISTINCT FROM m.total_patients

   OR f.total_appointments
      IS DISTINCT FROM m.total_appointments

   OR f.total_no_shows
      IS DISTINCT FROM m.total_no_shows