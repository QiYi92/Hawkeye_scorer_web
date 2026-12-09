"""SQL Server persistence for account, session, and login controls."""
from hashlib import sha256
from uuid import uuid4

from .store import Store, is_postgres

SESSION = '''
    FROM dbo.AuthSessions AS s JOIN dbo.AuthUsers AS u ON u.id = s.user_id
    WHERE s.token_hash = ? AND u.enabled = 1 AND s.revoked_at IS NULL
      AND s.expires_at > SYSUTCDATETIME()
      AND s.last_active > DATEADD(minute, -30, SYSUTCDATETIME())
      AND (u.must_change = 0 OR u.temporary_until > SYSUTCDATETIME())
'''


def audit(cursor, subject, event, outcome, correlation=None):
    cursor.execute('INSERT dbo.AuthAudit (subject, event, outcome, correlation_id) VALUES (?, ?, ?, ?)',
                   subject, event, outcome, correlation or str(uuid4()))


def revoke_account(cursor, account_id):
    cursor.execute('UPDATE dbo.AuthSessions SET revoked_at = SYSUTCDATETIME() '
                   'WHERE user_id = ? AND revoked_at IS NULL', account_id)


def release_account_attempt(cursor, name, bucket):
    cursor.execute('UPDATE dbo.AuthThrottle SET attempts = attempts - 1 '
                   'WHERE scope_key = CONVERT(varchar(100), ?) AND window_start = ? AND attempts > 0',
                   'account:' + name, bucket)


def auth_store(connection):
    if is_postgres(connection):
        from .postgres_auth import PostgresAuthStore
        return PostgresAuthStore(connection)
    return AuthStore(connection)


class AuthStore(Store):
    def reserve_login(self, name, ip, correlation):
        with self.cursor() as cursor:
            now = cursor.execute('SELECT SYSUTCDATETIME()').fetchone()[0]
            for key, minutes, limit in (('ip:' + ip, 1, 20), ('account:' + name, 15, 5)):
                bucket = now.replace(minute=now.minute // minutes * minutes, second=0, microsecond=0)
                row = cursor.execute(
                    'SELECT attempts, reported FROM dbo.AuthThrottle WITH (UPDLOCK, HOLDLOCK) '
                    'WHERE scope_key = CONVERT(varchar(100), ?) AND window_start = ?', key, bucket,
                ).fetchone()
                if row and row.attempts >= limit:
                    if not row.reported:
                        cursor.execute('UPDATE dbo.AuthThrottle SET reported = 1 '
                                       'WHERE scope_key = CONVERT(varchar(100), ?) AND window_start = ?',
                                       key, bucket)
                        audit(cursor, name or None, 'login_throttled', 'denied', correlation)
                    return None, minutes * 60 - (now.minute % minutes) * 60 - now.second
                if row:
                    cursor.execute('UPDATE dbo.AuthThrottle SET attempts = attempts + 1 '
                                   'WHERE scope_key = CONVERT(varchar(100), ?) AND window_start = ?', key, bucket)
                else:
                    cursor.execute('INSERT dbo.AuthThrottle (scope_key, window_start, attempts) VALUES (?, ?, 1)',
                                   key, bucket)
            return bucket, None

    def credentials(self, name):
        with self.cursor() as cursor:
            return cursor.execute('SELECT id, password_hash FROM dbo.AuthUsers '
                                  'WHERE name_key = CONVERT(varchar(32), ?)', name).fetchone()

    def record_failure(self, name, event, correlation):
        with self.cursor() as cursor:
            audit(cursor, name or None, event, 'denied', correlation)

    def issue(self, account, name, bucket, token, previous, correlation):
        with self.cursor() as cursor:
            user = cursor.execute(
                'SELECT id FROM dbo.AuthUsers WITH (UPDLOCK) WHERE id = ? AND password_hash = ? AND enabled = 1 '
                'AND (must_change = 0 OR temporary_until > SYSUTCDATETIME())',
                account.id, account.password_hash,
            ).fetchone()
            if not user:
                audit(cursor, name, 'login', 'denied', correlation)
                return False
            if previous:
                cursor.execute('UPDATE dbo.AuthSessions SET revoked_at = SYSUTCDATETIME() '
                               'WHERE token_hash = ? AND revoked_at IS NULL', digest(previous))
            cursor.execute('INSERT dbo.AuthSessions (token_hash, user_id) VALUES (?, ?)', digest(token), user.id)
            release_account_attempt(cursor, name, bucket)
            audit(cursor, name, 'login', 'success', correlation)
            return True

    def session(self, token):
        with self.cursor() as cursor:
            return cursor.execute(
                'SELECT u.id, u.username, u.name_key, u.role, u.avatar_key, u.must_change ' + SESSION,
                digest(token),
            ).fetchone()

    def activity(self, token):
        with self.cursor() as cursor:
            cursor.execute('UPDATE s SET last_active = SYSUTCDATETIME() ' + SESSION +
                           ' AND s.last_active <= DATEADD(minute, -1, SYSUTCDATETIME())', digest(token))

    def logout(self, token, name, correlation):
        with self.cursor() as cursor:
            cursor.execute('UPDATE dbo.AuthSessions SET revoked_at = SYSUTCDATETIME() '
                           'WHERE token_hash = ? AND revoked_at IS NULL', digest(token))
            if cursor.rowcount:
                audit(cursor, name, 'logout', 'success', correlation)

    def change_password(self, account, token, password_hash, bucket, correlation):
        with self.cursor() as cursor:
            current = cursor.execute(
                'SELECT id FROM dbo.AuthUsers WITH (UPDLOCK) WHERE id = ? AND enabled = 1 AND password_hash = ?',
                account.id, account.password_hash,
            ).fetchone()
            if not current or not cursor.execute('SELECT u.id ' + SESSION + ' AND u.id = ?',
                                                  digest(token), account.id).fetchone():
                return False
            cursor.execute('UPDATE dbo.AuthUsers SET password_hash = ?, must_change = 0, temporary_until = NULL '
                           'WHERE id = ?', password_hash, account.id)
            revoke_account(cursor, account.id)
            release_account_attempt(cursor, account.name_key, bucket)
            audit(cursor, account.name_key, 'password_change', 'success', correlation)
            return True

    def password_record(self, account_id):
        with self.cursor() as cursor:
            return cursor.execute('SELECT id, name_key, password_hash FROM dbo.AuthUsers WHERE id = ?',
                                  account_id).fetchone()


def digest(token):
    return sha256(token.encode('ascii')).digest()
