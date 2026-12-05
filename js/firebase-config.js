/* ══════════════════════════════════════════════════════
 *  UNINO — Firebase Configuration (Offline-Safe Boot)
 * ══════════════════════════════════════════════════════
 *
 *  Firestore security rules are defined in `firestore.rules`
 *  and deployed via `firebase deploy --only firestore:rules`.
 */

const firebaseConfig = {
  apiKey: "AIzaSyClbenDcEzwjAiEO8x8-5atWsrFKrQpdgc",
  authDomain: "unino-b215f.firebaseapp.com",
  projectId: "unino-b215f",
  storageBucket: "unino-b215f.firebasestorage.app",
  messagingSenderId: "174182514516",
  appId: "1:174182514516:web:8e91c12857fc01707bd2c1",
  measurementId: "G-SHQ1FB28Y5"
};

function createOfflineFirestoreStub() {
  const emptySnap = { empty: true, size: 0, docs: [], docChanges: () => [], forEach: () => {} };
  const emptyDoc = { exists: false, id: '', data: () => ({}) };
  const makeQuery = () => {
    const q = {
      where: () => q,
      orderBy: () => q,
      limit: () => q,
      startAfter: () => q,
      get: () => Promise.resolve(emptySnap),
      onSnapshot: (onNext) => {
        try { if (typeof onNext === 'function') setTimeout(() => onNext(emptySnap), 0); } catch (_) {}
        return () => {};
      }
    };
    return q;
  };
  const makeDocRef = (id = '') => ({
    id,
    get: () => Promise.resolve({ ...emptyDoc, id }),
    set: () => Promise.reject(new Error('offline-firestore-unavailable')),
    update: () => Promise.reject(new Error('offline-firestore-unavailable')),
    delete: () => Promise.reject(new Error('offline-firestore-unavailable')),
    onSnapshot: () => () => {},
    collection: () => makeColRef()
  });
  const makeColRef = () => ({
    ...makeQuery(),
    doc: (id = '') => makeDocRef(id),
    add: () => Promise.reject(new Error('offline-firestore-unavailable'))
  });
  return {
    settings: () => {},
    collection: () => makeColRef(),
    batch: () => ({ set: () => {}, update: () => {}, delete: () => {}, commit: () => Promise.reject(new Error('offline-firestore-unavailable')) })
  };
}

let auth;
let db;
if (typeof firebase !== 'undefined' && typeof firebase.initializeApp === 'function') {
  firebase.initializeApp(firebaseConfig);
  auth = firebase.auth();
  db = firebase.firestore();
  db.settings({
    merge: true
  });
  try {
    db.enablePersistence({ synchronizeTabs: true }).catch(() => {});
  } catch (_) {}
  window.UNIBO_OFFLINE_SDK_FALLBACK = false;
} else {
  window.UNIBO_OFFLINE_SDK_FALLBACK = true;
  // Provide safe offline stubs so 360° Campus Tour, Buildings, Residences & Timetable still launch cleanly offline
  window.firebase = window.firebase || {
    firestore: {
      FieldValue: {
        serverTimestamp: () => new Date(),
        increment: n => n,
        arrayUnion: (...a) => a,
        arrayRemove: (...a) => a
      },
      Timestamp: { fromDate: d => d }
    }
  };
  auth = {
    currentUser: null,
    onAuthStateChanged: cb => { setTimeout(() => { try { cb(null); } catch (_) {} }, 0); return () => {}; },
    signOut: () => Promise.resolve(),
    signInWithEmailAndPassword: () => Promise.reject({ code: 'auth/network-request-failed' }),
    createUserWithEmailAndPassword: () => Promise.reject({ code: 'auth/network-request-failed' }),
    sendPasswordResetEmail: () => Promise.reject({ code: 'auth/network-request-failed' })
  };
  db = createOfflineFirestoreStub();
}

// Storage disabled (requires paid plan) — profile pictures use Azure Blob Storage, other media uses R2
const storage = null;

// Public Firebase Web API key, used by Appwrite bridge to verify Firebase ID tokens.
window.UNINO_FIREBASE_WEB_API_KEY = window.UNINO_FIREBASE_WEB_API_KEY || firebaseConfig.apiKey;

// Public Appwrite metadata (safe in client). Do NOT put Appwrite API keys here.
const DEFAULT_APPWRITE_ENDPOINT = 'https://fra.cloud.appwrite.io/v1';
const DEFAULT_APPWRITE_PROJECT_ID = '69dd43b6002414cdfb70';
const DEFAULT_APPWRITE_PROJECT_NAME = 'unibo';

window.UNINO_APPWRITE_ENDPOINT = window.UNINO_APPWRITE_ENDPOINT || DEFAULT_APPWRITE_ENDPOINT;
window.UNINO_APPWRITE_PROJECT_ID = window.UNINO_APPWRITE_PROJECT_ID || DEFAULT_APPWRITE_PROJECT_ID;
window.UNINO_APPWRITE_PROJECT_NAME = window.UNINO_APPWRITE_PROJECT_NAME || DEFAULT_APPWRITE_PROJECT_NAME;
const DEFAULT_APPWRITE_PUSH_PROVIDER_ID = '69dd5e4600355126b5b0';
window.UNINO_APPWRITE_PUSH_PROVIDER_ID = window.UNINO_APPWRITE_PUSH_PROVIDER_ID || DEFAULT_APPWRITE_PUSH_PROVIDER_ID;

const DEFAULT_APPWRITE_BRIDGE_BASE_URL = 'https://69dd474c000ed9db9d03.fra.appwrite.run';
const appwriteBridgeBase = String(
  window.UNINO_APPWRITE_BRIDGE_BASE_URL
  || window.UNINO_APPWRITE_BRIDGE_RUN_URL
  || DEFAULT_APPWRITE_BRIDGE_BASE_URL
).trim().replace(/\/+$/, '');

window.UNINO_APPWRITE_SYNC_URL = window.UNINO_APPWRITE_SYNC_URL || (appwriteBridgeBase ? `${appwriteBridgeBase}/push-sync` : '');
window.UNINO_APPWRITE_SYNC_URLS = window.UNINO_APPWRITE_SYNC_URLS || (
  window.UNINO_APPWRITE_SYNC_URL ? [window.UNINO_APPWRITE_SYNC_URL] : []
);

window.UNINO_APPWRITE_EVENT_SYNC_URL = window.UNINO_APPWRITE_EVENT_SYNC_URL || (appwriteBridgeBase ? `${appwriteBridgeBase}/event-sync` : '');
window.UNINO_APPWRITE_EVENT_SYNC_URLS = window.UNINO_APPWRITE_EVENT_SYNC_URLS || (
  window.UNINO_APPWRITE_EVENT_SYNC_URL ? [window.UNINO_APPWRITE_EVENT_SYNC_URL] : []
);
window.UNINO_APPWRITE_FEED_RANK_URL = window.UNINO_APPWRITE_FEED_RANK_URL || (appwriteBridgeBase ? `${appwriteBridgeBase}/feed/rank` : '');
window.UNINO_APPWRITE_FEED_IMPRESSIONS_URL = window.UNINO_APPWRITE_FEED_IMPRESSIONS_URL || (appwriteBridgeBase ? `${appwriteBridgeBase}/feed/impressions` : '');
window.UNINO_APPWRITE_FEED_FEEDBACK_URL = window.UNINO_APPWRITE_FEED_FEEDBACK_URL || (appwriteBridgeBase ? `${appwriteBridgeBase}/feed/feedback` : '');
