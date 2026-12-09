from contextlib import contextmanager
from uuid import uuid4


class DatabaseUnavailable(Exception):
    pass


class RunConflict(Exception):
    pass


RUN_COLUMNS = '''
    LOWER(CONVERT(varchar(36), id)) AS id, source_name, duration_seconds, status,
    stop_requested, CAST(media_seconds AS float) AS media_seconds, queued_segments,
    pending_scoring_segments, completed_scoring_segments,
    pending_scoring_segments + completed_scoring_segments AS total_segments,
    CONVERT(varchar(23), created_at, 126) + 'Z' AS created_at,
    CONVERT(varchar(23), started_at, 126) + 'Z' AS started_at,
    CONVERT(varchar(23), finished_at, 126) + 'Z' AS finished_at, message
'''

SCORED_COUNT = "COUNT(CASE WHEN score_status = N'已计分' THEN 1 END)"
RUN_LANDING_COUNTS = f'''
    CROSS APPLY (
        SELECT COUNT(*) AS landing_count, {SCORED_COUNT} AS scored_landings
        FROM dbo.HawkeyeLandings WHERE run_id = runs.id
    ) AS totals
'''


def records(cursor):
    names = [item[0] for item in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def is_postgres(connection):
    return bool(connection and connection.startswith(('postgresql://', 'postgres://')))


def scoring_store(connection):
    if is_postgres(connection):
        from .postgres_store import PostgresStore
        return PostgresStore(connection)
    return Store(connection)


class Store:
    def __init__(self, connection):
        self.connection = connection

    @contextmanager
    def cursor(self):
        if not self.connection:
            raise DatabaseUnavailable('未配置 SQL Server 连接')
        try:
            import pyodbc
        except ImportError as error:
            raise DatabaseUnavailable('无法加载 SQL Server ODBC 驱动') from error
        connection = None
        try:
            connection = pyodbc.connect(self.connection, timeout=5)
            connection.timeout = 8
            yield connection.cursor()
            connection.commit()
        except pyodbc.IntegrityError as error:
            if 'UX_HawkeyeRuns_active' in str(error):
                raise RunConflict() from None
            raise DatabaseUnavailable('SQL Server 拒绝写入') from None
        except pyodbc.Error:
            raise DatabaseUnavailable('SQL Server 连接或查询失败') from None
        finally:
            if connection is not None:
                connection.close()

    def runs(self):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT TOP (50) {RUN_COLUMNS}, totals.scored_landings
                FROM dbo.HawkeyeRuns AS runs {RUN_LANDING_COUNTS}
                WHERE deleted_at IS NULL ORDER BY created_at DESC, id
            ''')
            return records(cursor)

    def run(self, run_id):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT {RUN_COLUMNS}, totals.scored_landings
                FROM dbo.HawkeyeRuns AS runs {RUN_LANDING_COUNTS}
                WHERE id = ? AND deleted_at IS NULL
            ''', run_id)
            return next(iter(records(cursor)), None)

    def history(self, offset):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT {RUN_COLUMNS}, totals.landing_count, totals.scored_landings
                FROM dbo.HawkeyeRuns AS runs {RUN_LANDING_COUNTS}
                WHERE active_slot IS NULL AND deleted_at IS NULL
                ORDER BY created_at DESC, id
                OFFSET ? ROWS FETCH NEXT 51 ROWS ONLY
            ''', offset)
            rows = records(cursor)
            return {'runs': rows[:50], 'has_more': len(rows) > 50}

    def delete_history(self, run_id, remove_files):
        with self.cursor() as cursor:
            cursor.execute('''
                SELECT active_slot FROM dbo.HawkeyeRuns WITH (UPDLOCK, HOLDLOCK) WHERE id = ?
            ''', run_id)
            row = cursor.fetchone()
            if row is None:
                return 'missing'
            if row[0] is not None:
                return 'active'
            cursor.execute('DELETE FROM dbo.HawkeyeLandings WHERE run_id = ?', run_id)
            cursor.execute('DELETE FROM dbo.HawkeyeRuns WHERE id = ?', run_id)
            # A filesystem error leaves the database transaction uncommitted so it can be retried.
            remove_files()
            return 'deleted'

    def create(self, name, duration):
        run_id = str(uuid4())
        with self.cursor() as cursor:
            cursor.execute('''
                INSERT dbo.HawkeyeRuns (id, source_name, duration_seconds, status, active_slot,
                                         pending_scoring_segments, completed_scoring_segments)
                VALUES (?, ?, ?, 'queued', 1, 0, 0)
            ''', run_id, name, duration)
        return run_id

    def stop(self, run_id):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE dbo.HawkeyeRuns
                SET status = CASE WHEN status = 'queued' THEN 'stopped' ELSE 'stopping' END,
                    stop_requested = 1,
                    active_slot = CASE WHEN status = 'queued' THEN NULL ELSE active_slot END,
                    finished_at = CASE WHEN status = 'queued' THEN SYSUTCDATETIME() ELSE NULL END
                WHERE id = ? AND status IN ('queued', 'running', 'stopping')
            ''', run_id)
            return cursor.rowcount > 0

    def claim(self):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE dbo.HawkeyeRuns
                SET status = 'running', started_at = SYSUTCDATETIME()
                OUTPUT LOWER(CONVERT(varchar(36), inserted.id)) AS id, inserted.duration_seconds
                WHERE active_slot = 1 AND status = 'queued'
            ''')
            return next(iter(records(cursor)), None)

    def interrupted(self):
        with self.cursor() as cursor:
            cursor.execute("SELECT LOWER(CONVERT(varchar(36), id)) AS id FROM dbo.HawkeyeRuns WHERE status IN ('running', 'stopping')")
            return records(cursor)

    def progress(self, run_id, seconds, queued, pending, completed):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE dbo.HawkeyeRuns SET media_seconds = ?, queued_segments = ?,
                    pending_scoring_segments = ?, completed_scoring_segments = ?
                OUTPUT inserted.stop_requested
                WHERE id = ? AND status IN ('running','stopping')
            ''', round(seconds, 3), queued, pending, completed, run_id)
            row = cursor.fetchone()
            return row is None or bool(row[0])

    def finish(self, run_id, status, message=None):
        with self.cursor() as cursor:
            cursor.execute('''
                UPDATE dbo.HawkeyeRuns
                SET status = CASE WHEN ? = 'completed' AND stop_requested = 1 THEN 'stopped' ELSE ? END,
                    active_slot = NULL, finished_at = SYSUTCDATETIME(), queued_segments = 0, message = ?
                WHERE id = ? AND status IN ('running','stopping')
            ''', status, status, message, run_id)

    def landing(self, run_id, sequence):
        with self.cursor() as cursor:
            cursor.execute('''
                SELECT 1 FROM dbo.HawkeyeLandings AS landing
                JOIN dbo.HawkeyeRuns AS run ON run.id = landing.run_id
                WHERE landing.run_id = ? AND landing.sequence_no = ? AND run.deleted_at IS NULL
            ''', run_id, sequence)
            return cursor.fetchone() is not None

    def landing_ids(self, run_id):
        with self.cursor() as cursor:
            cursor.execute('SELECT sequence_no FROM dbo.HawkeyeLandings WHERE run_id = ?', run_id)
            return {row[0] for row in cursor.fetchall()}

    def landings(self, run_id, before):
        with self.cursor() as cursor:
            cursor.execute(f'''
                SELECT COUNT(*) AS total, {SCORED_COUNT} AS scored
                FROM dbo.HawkeyeLandings WHERE run_id = ?
            ''', run_id)
            totals = records(cursor)[0]
            cursor.execute('''
                SELECT TOP (101) sequence_no, CAST(contact_seconds AS float) AS contact_seconds, score, score_status
                FROM dbo.HawkeyeLandings WHERE run_id = ? AND sequence_no < ?
                ORDER BY sequence_no DESC
            ''', run_id, before)
            rows = records(cursor)
            return dict(totals, rows=rows[:100], next_before=rows[99]['sequence_no'] if len(rows) > 100 else None)

    def publish(self, run_id, sequence, seconds, score, status):
        with self.cursor() as cursor:
            cursor.execute('''
                INSERT dbo.HawkeyeLandings (run_id, sequence_no, contact_seconds, score, score_status)
                SELECT ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM dbo.HawkeyeLandings WITH (UPDLOCK, HOLDLOCK)
                    WHERE run_id = ? AND sequence_no = ?
                )
            ''', run_id, sequence, seconds, score, status, run_id, sequence)
