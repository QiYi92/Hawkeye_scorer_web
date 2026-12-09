"""PostgreSQL transactions for Hawkeye scoring runs."""
from contextlib import contextmanager
from uuid import uuid4

from .store import DatabaseUnavailable, RunConflict, records

RUN_COLUMNS = '''
    id::text AS id, source_name, duration_seconds, status, stop_requested,
    media_seconds::double precision AS media_seconds, queued_segments,
    pending_scoring_segments, completed_scoring_segments,
    pending_scoring_segments + completed_scoring_segments AS total_segments,
    to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS created_at,
    to_char(started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS started_at,
    to_char(finished_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS finished_at, message
'''
SCORED_COUNT = "COUNT(*) FILTER (WHERE score_status = '已计分')"
RUN_LANDING_COUNTS = f'''
    CROSS JOIN LATERAL (
        SELECT COUNT(*) AS landing_count, {SCORED_COUNT} AS scored_landings
        FROM hawkeye_landings WHERE run_id = runs.id
    ) AS totals
'''


class PostgresStore:
    def __init__(self, connection):
        self.connection = connection

    @contextmanager
    def cursor(self):
        try:
            import psycopg
            from psycopg.rows import namedtuple_row
        except ImportError:
            raise DatabaseUnavailable('无法加载 PostgreSQL 驱动') from None
        try:
            with psycopg.connect(self.connection, connect_timeout=5, row_factory=namedtuple_row,
                                 options='-c statement_timeout=8000 -c timezone=UTC') as connection:
                with connection.cursor() as cursor:
                    yield cursor
        except psycopg.errors.UniqueViolation as error:
            if error.diag.constraint_name == 'hawkeye_runs_active':
                raise RunConflict() from None
            raise DatabaseUnavailable('PostgreSQL 拒绝重复写入') from None
        except psycopg.Error:
            raise DatabaseUnavailable('PostgreSQL 连接或查询失败') from None

    def runs(self):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT {RUN_COLUMNS}, totals.scored_landings
                FROM hawkeye_runs AS runs {RUN_LANDING_COUNTS}
                WHERE deleted_at IS NULL ORDER BY created_at DESC, id LIMIT 50
            ''')
            return records(cursor)

    def run(self, run_id):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT {RUN_COLUMNS}, totals.scored_landings
                FROM hawkeye_runs AS runs {RUN_LANDING_COUNTS}
                WHERE id = %s AND deleted_at IS NULL
            ''', (run_id,))
            return next(iter(records(cursor)), None)

    def history(self, offset):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT {RUN_COLUMNS}, totals.landing_count, totals.scored_landings
                FROM hawkeye_runs AS runs {RUN_LANDING_COUNTS}
                WHERE active_slot IS NULL AND deleted_at IS NULL
                ORDER BY created_at DESC, id LIMIT 51 OFFSET %s
            ''', (offset,))
            rows = records(cursor)
            return {'runs': rows[:50], 'has_more': len(rows) > 50}

    def delete_history(self, run_id, remove_files):
        with self.cursor() as cursor:
            row = cursor.execute('SELECT active_slot FROM hawkeye_runs WHERE id = %s FOR UPDATE',
                                 (run_id,)).fetchone()
            if row is None:
                return 'missing'
            if row.active_slot is not None:
                return 'active'
            cursor.execute('DELETE FROM hawkeye_landings WHERE run_id = %s', (run_id,))
            cursor.execute('DELETE FROM hawkeye_runs WHERE id = %s', (run_id,))
            remove_files()
            return 'deleted'

    def create(self, name, duration):
        run_id = uuid4()
        with self.cursor() as cursor:
            cursor.execute('''
                INSERT INTO hawkeye_runs (id, source_name, duration_seconds, status, active_slot,
                                          pending_scoring_segments, completed_scoring_segments)
                VALUES (%s, %s, %s, 'queued', 1, 0, 0)
            ''', (run_id, name, duration))
        return str(run_id)

    def stop(self, run_id):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE hawkeye_runs
                SET status = CASE WHEN status = 'queued' THEN 'stopped' ELSE 'stopping' END,
                    stop_requested = true,
                    active_slot = CASE WHEN status = 'queued' THEN NULL ELSE active_slot END,
                    finished_at = CASE WHEN status = 'queued' THEN clock_timestamp() ELSE NULL END
                WHERE id = %s AND status IN ('queued', 'running', 'stopping')
            ''', (run_id,))
            return cursor.rowcount > 0

    def claim(self):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE hawkeye_runs SET status = 'running', started_at = clock_timestamp()
                WHERE active_slot = 1 AND status = 'queued'
                RETURNING id::text AS id, duration_seconds
            ''')
            return next(iter(records(cursor)), None)

    def interrupted(self):
        with self.cursor() as cursor:
            cursor.execute("SELECT id::text AS id FROM hawkeye_runs WHERE status IN ('running', 'stopping')")
            return records(cursor)

    def progress(self, run_id, seconds, queued, pending, completed):
        with self.cursor() as cursor:
            row = cursor.execute('''
                UPDATE hawkeye_runs SET media_seconds = %s, queued_segments = %s,
                    pending_scoring_segments = %s, completed_scoring_segments = %s
                WHERE id = %s AND status IN ('running','stopping') RETURNING stop_requested
            ''', (round(seconds, 3), queued, pending, completed, run_id)).fetchone()
            return row is None or row.stop_requested

    def finish(self, run_id, status, message=None):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE hawkeye_runs
                SET status = CASE WHEN %s::text = 'completed' AND stop_requested THEN 'stopped' ELSE %s END,
                    active_slot = NULL, finished_at = clock_timestamp(), queued_segments = 0, message = %s
                WHERE id = %s AND status IN ('running','stopping')
            ''', (status, status, message, run_id))

    def landing(self, run_id, sequence):
        with self.cursor() as cursor:
            return cursor.execute('''
                SELECT 1 FROM hawkeye_landings AS landing
                JOIN hawkeye_runs AS run ON run.id = landing.run_id
                WHERE landing.run_id = %s AND landing.sequence_no = %s AND run.deleted_at IS NULL
            ''', (run_id, sequence)).fetchone() is not None

    def landing_ids(self, run_id):
        with self.cursor() as cursor:
            cursor.execute('SELECT sequence_no FROM hawkeye_landings WHERE run_id = %s', (run_id,))
            return {row.sequence_no for row in cursor}

    def landings(self, run_id, before):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT COUNT(*) AS total, {SCORED_COUNT} AS scored
                FROM hawkeye_landings WHERE run_id = %s
            ''', (run_id,))
            totals = records(cursor)[0]
            cursor.execute('''
                SELECT sequence_no, contact_seconds::double precision AS contact_seconds, score, score_status
                FROM hawkeye_landings WHERE run_id = %s AND sequence_no < %s
                ORDER BY sequence_no DESC LIMIT 101
            ''', (run_id, before))
            rows = records(cursor)
            return dict(totals, rows=rows[:100], next_before=rows[99]['sequence_no'] if len(rows) > 100 else None)

    def publish(self, run_id, sequence, seconds, score, status):
        with self.cursor() as cursor:
            cursor.execute('''
                INSERT INTO hawkeye_landings (run_id, sequence_no, contact_seconds, score, score_status)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (run_id, sequence_no) DO NOTHING
            ''', (run_id, sequence, seconds, score, status))
