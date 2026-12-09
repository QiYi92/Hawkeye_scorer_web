-- Run as the database owner after creating the local hawkeye LOGIN role.
BEGIN;
REVOKE CONNECT ON DATABASE hawkeye FROM PUBLIC;
GRANT CONNECT ON DATABASE hawkeye TO hawkeye;
GRANT USAGE ON SCHEMA public TO hawkeye;
GRANT SELECT, INSERT, UPDATE, DELETE ON hawkeye_runs TO hawkeye;
GRANT SELECT, INSERT, DELETE ON hawkeye_landings TO hawkeye;
GRANT SELECT ON auth_users TO hawkeye;
GRANT UPDATE (password_hash, must_change, temporary_until) ON auth_users TO hawkeye;
GRANT SELECT, INSERT, UPDATE ON auth_sessions, auth_throttle TO hawkeye;
GRANT INSERT ON auth_audit TO hawkeye;
GRANT USAGE ON SEQUENCE auth_audit_id_seq TO hawkeye;
COMMIT;
