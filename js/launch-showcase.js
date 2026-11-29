/**
 * Unibo Launch Showcase Ecosystem — South African NWU Mahikeng Campus (2027 Relaunch)
 * Coherent, toggleable showcase content (controlled live via Admin Command Center -> Overview).
 * All IDs are prefixed with `sc_` so toggling Showcase OFF instantly removes 100% of showcase
 * content without leaving stray documents in production Firestore collections.
 */
(function initUniboLaunchShowcase(global) {
  'use strict';

  const SHOWCASE_STORAGE_KEY = 'unibo_launch_showcase_enabled_v1';

  function buildRelativeDate(daysFromNow = 2) {
    const d = new Date(Date.now() + daysFromNow * 86400000);
    const yyyy = d.getFullYear();
    const mm = String(d.getMonth() + 1).padStart(2, '0');
    const dd = String(d.getDate()).padStart(2, '0');
    return `${yyyy}-${mm}-${dd}`;
  }

  function secsAgo(hours = 1) {
    return { seconds: Math.floor(Date.now() / 1000) - Math.round(hours * 3600) };
  }

  // ─── 1. Coherent Cast of 12 South African NWU Students (6 Incoming 2027 + 6 Seniors/Mentors) ───
  const PROFILES_LIST = [
    {
      id: 'sc_thabo_mokoena',
      uid: 'sc_thabo_mokoena',
      isShowcase: true,
      displayName: 'Thabo Mokoena',
      firstName: 'Thabo',
      lastName: 'Mokoena',
      email: '49201184@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Unit 5 · Mahikeng',
      major: 'Human Movement Sciences',
      course: 'Human Movement Sciences',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Male',
      bio: 'Starting Human Movement Sciences in 2027 at NWU Mahikeng! Looking for 5-a-side football mates, gym partners, and fellow HMS freshers before orientation.',
      modules: ['MBWK111', 'MBWK121', 'ANAT111', 'ALDE111'],
      interests: ['Football', 'Fitness', 'Running', 'Music & Amapiano'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82805,
      geoLng: 25.60815,
      locationName: 'D2 · Courts',
      photoURL: 'https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_siyabonga_khumalo',
      uid: 'sc_siyabonga_khumalo',
      isShowcase: true,
      displayName: 'Siyabonga Khumalo',
      firstName: 'Siyabonga',
      lastName: 'Khumalo',
      email: '49318422@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Mmabatho Unit 2',
      major: 'BCom Financial Accountancy',
      course: 'BCom Financial Accountancy',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Male',
      bio: 'Ngiqala i-BCom Accounting ngo-2027 e-NWU Mahikeng 📊 Ngisuka eThekwini. Football, business & study groups — asixhumane!',
      modules: ['ACCF111', 'BMAN111', 'ECON111', 'STFM111'],
      interests: ['Football', 'Entrepreneurship', 'Study Groups', 'Music & Amapiano'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82668,
      geoLng: 25.60945,
      locationName: 'A3 · Teaching Centre',
      photoURL: 'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_zanele_mthembu',
      uid: 'sc_zanele_mthembu',
      isShowcase: true,
      displayName: 'Zanele Mthembu',
      firstName: 'Zanele',
      lastName: 'Mthembu',
      email: '49402219@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Bophelo Residence',
      major: 'Human Movement Sciences',
      course: 'Human Movement Sciences',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Female',
      bio: 'Incoming 2027 Human Movement Sciences student 🏃🏾‍♀️ Obsessed with fitness, football, netball & meal prep. Can’t wait for Mahikeng orientation!',
      modules: ['MBWK111', 'ANAT111', 'ALDE111', 'WVNS111'],
      interests: ['Fitness', 'Football', 'Netball', 'Cooking & Food'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82785,
      geoLng: 25.60845,
      locationName: 'Block D · Sports Precinct',
      photoURL: 'https://images.unsplash.com/photo-1531123897727-8f129e1688ce?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_naledi_sithole',
      uid: 'sc_naledi_sithole',
      isShowcase: true,
      displayName: 'Naledi Sithole',
      firstName: 'Naledi',
      lastName: 'Sithole',
      email: '49510394@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Unit 5 · Gate 2',
      major: 'BSc Computer Science & IT',
      course: 'BSc Computer Science & IT',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Female',
      bio: '2027 BSc CS & IT fresher 💻 Learning Python before classes start. Into coding, anime, photography & late-night study sessions at A7 Library.',
      modules: ['CMPG111', 'MTHS111', 'STTN111', 'WVNS111'],
      interests: ['Coding & Tech', 'Study Groups', 'Photography', 'Movies & Anime'],
      status: 'study',
      manualStatus: 'study',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82648,
      geoLng: 25.60988,
      locationName: 'A7 · Library',
      photoURL: 'https://images.unsplash.com/photo-1524504388940-b1c1722653e1?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_lerato_modise',
      uid: 'sc_lerato_modise',
      isShowcase: true,
      displayName: 'Lerato Modise',
      firstName: 'Lerato',
      lastName: 'Modise',
      email: '49608831@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Sedibeng Residence',
      major: 'LLB Law',
      course: 'LLB Law',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Female',
      bio: 'Future advocate · Incoming 2027 LLB ⚖️ Love debate, books, gospel choir & campus fashion. Always down to connect with fellow Law first-years!',
      modules: ['IURI111', 'IURI121', 'IURI171', 'ALDE111'],
      interests: ['Debate & Law', 'Reading & Writing', 'Gospel & Choir', 'Fashion & Hair'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82712,
      geoLng: 25.61025,
      locationName: 'Block B · Law Precinct',
      photoURL: 'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_bongani_dlamini',
      uid: 'sc_bongani_dlamini',
      isShowcase: true,
      displayName: 'Bongani Dlamini',
      firstName: 'Bongani',
      lastName: 'Dlamini',
      email: '49711205@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Moving from KZN to Unit 5',
      major: 'BSc Agriculture (Animal Science)',
      course: 'BSc Agriculture (Animal Science)',
      year: 'Incoming 2027',
      intakeYear: 2027,
      gender: 'Male',
      bio: 'Sawubona Mahikeng! 🐄 Ngisuka ePietermaritzburg ngizofunda i-Agriculture ngo-2027. Rugby, outdoors, braai & good vibes.',
      modules: ['ANSC111', 'CHEM111', 'BIOL111', 'ALDE111'],
      interests: ['Rugby', 'Hiking & Outdoors', 'Cooking & Food', 'Music & Amapiano'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82615,
      geoLng: 25.60870,
      locationName: 'NWU Main Gate',
      photoURL: 'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_katlego_molefe',
      uid: 'sc_katlego_molefe',
      isShowcase: true,
      displayName: 'Katlego Molefe',
      firstName: 'Katlego',
      lastName: 'Molefe',
      email: '38291048@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Lost City Residence',
      major: 'BSc Computer Science & IT',
      course: 'BSc Computer Science & IT',
      year: 'Year 3',
      gender: 'Male',
      bio: '3rd Year CS & Peer Tutor for CMPG111/121 💻 Helping incoming 2027 students survive registration, eFundi, and Mahikeng campus life.',
      modules: ['CMPG111', 'CMPG121', 'CMPG211', 'MTHS111'],
      interests: ['Coding & Tech', 'Study Groups', 'Gaming', 'Football'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82672,
      geoLng: 25.60965,
      locationName: 'A6 · Great Hall',
      photoURL: 'https://images.unsplash.com/photo-1539571696357-5a69c17a67c6?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_nompumelelo_nkosi',
      uid: 'sc_nompumelelo_nkosi',
      isShowcase: true,
      displayName: 'Nompumelelo Nkosi',
      firstName: 'Nompumelelo',
      lastName: 'Nkosi',
      email: '41209876@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Unit 5 Accredited Res',
      major: 'BCom Financial Accountancy',
      course: 'BCom Financial Accountancy',
      year: 'Year 2',
      gender: 'Female',
      bio: '2nd Year BCom Accounting ✨ Student hairstylist (Knotless braids & cornrows in Unit 5). Ngiyasiza aba-2027 nge-ACCF111 ne-NSFAS tips!',
      modules: ['ACCF111', 'ACCF211', 'BMAN111', 'ECON111'],
      interests: ['Entrepreneurship', 'Fashion & Hair', 'Study Groups', 'Gospel & Choir'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82635,
      geoLng: 25.60918,
      locationName: 'A3 · Teaching Centre',
      photoURL: 'https://images.unsplash.com/photo-1517841905240-472988babdf9?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_kagiso_phiri',
      uid: 'sc_kagiso_phiri',
      isShowcase: true,
      displayName: 'Kagiso Phiri',
      firstName: 'Kagiso',
      lastName: 'Phiri',
      email: '39112456@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Mmabatho Unit 6',
      major: 'BA Communication',
      course: 'BA Communication',
      year: 'Year 3',
      gender: 'Male',
      bio: 'Campus photographer, DJ & BA Comm 3rd year 📸🎵 Shooting student portraits & hosting Friday chill sessions on campus.',
      modules: ['KCOM111', 'KCOM211', 'KCOM311'],
      interests: ['Photography', 'Music & Amapiano', 'Dance', 'Entrepreneurship'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82695,
      geoLng: 25.60902,
      locationName: 'Student Centre',
      photoURL: 'https://images.unsplash.com/photo-1504257432389-52343af06ae3?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_anke_vandermerwe',
      uid: 'sc_anke_vandermerwe',
      isShowcase: true,
      displayName: 'Anke van der Merwe',
      firstName: 'Anke',
      lastName: 'van der Merwe',
      email: '42309112@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Khayalethu Residence',
      major: 'BEd Senior & FET Phase',
      course: 'BEd Senior & FET Phase',
      year: 'Year 2',
      gender: 'Female',
      bio: 'BEd 2nd Year & Orientation Volunteer 🌻 Organizing the 2027 First-Year Campus Tour starting at A7 Library. Ask me anything about campus!',
      modules: ['EDCC111', 'LIFE111', 'ALDE111'],
      interests: ['Volunteering', 'Fitness', 'Photography', 'Reading & Writing'],
      status: 'online',
      manualStatus: 'online',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82652,
      geoLng: 25.60980,
      locationName: 'A7 · Library',
      photoURL: 'https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_mpho_tshabalala',
      uid: 'sc_mpho_tshabalala',
      isShowcase: true,
      displayName: 'Mpho Tshabalala',
      firstName: 'Mpho',
      lastName: 'Tshabalala',
      email: '40182934@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Unit 5 · Kitchen Hub',
      major: 'BSc Nursing Sciences',
      course: 'BSc Nursing Sciences',
      year: 'Year 3',
      gender: 'Female',
      bio: 'Nursing 3rd year 🩺 Running fresh student Kota & Study Meal deliveries to Gate 2 and Res on Student Hustle. Fueling exam week!',
      modules: ['NURS111', 'ANAT111', 'NURS311'],
      interests: ['Cooking & Food', 'Fitness', 'Gospel & Choir', 'Entrepreneurship'],
      status: 'study',
      manualStatus: 'study',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82740,
      geoLng: 25.60855,
      locationName: 'Gate 2 · Student Strip',
      photoURL: 'https://images.unsplash.com/photo-1589156280159-27698a70f29e?w=300&h=300&fit=crop&crop=faces'
    },
    {
      id: 'sc_sipho_ndlovu',
      uid: 'sc_sipho_ndlovu',
      isShowcase: true,
      displayName: 'Sipho Ndlovu',
      firstName: 'Sipho',
      lastName: 'Ndlovu',
      email: '37901823@mynwu.ac.za',
      university: 'NWU',
      campus: 'Mahikeng',
      address: 'Sol Plaatje Residence',
      major: 'LLB Law',
      course: 'LLB Law',
      year: 'Year 4',
      gender: 'Male',
      bio: 'Final-year LLB & Moot Court Captain ⚖️ Helping 2027 Law students navigate IURI111, case briefs & campus life. Selling my res mini-fridge too!',
      modules: ['IURI111', 'IURI211', 'IURI411'],
      interests: ['Debate & Law', 'Reading & Writing', 'Rugby', 'Study Groups'],
      status: 'study',
      manualStatus: 'study',
      isVerified: true,
      manualVerified: true,
      allowAnonymousMessages: true,
      geoLat: -25.82715,
      geoLng: 25.61040,
      locationName: 'Block B · Law Precinct',
      photoURL: 'https://images.unsplash.com/photo-1522529599102-193c0d76b5b6?w=300&h=300&fit=crop&crop=faces'
    }
  ];

  const PROFILES_BY_ID = {};
  PROFILES_LIST.forEach(p => { PROFILES_BY_ID[p.id] = p; });

  // ─── 2. Coherent Feed Posts (English + isiZulu + Polls + Module Tags + Whisper) ───
  function buildPosts() {
    return [
      {
        id: 'sc_post_siyabonga_zulu_2027',
        isShowcase: true,
        authorId: 'sc_siyabonga_khumalo',
        authorName: 'Siyabonga Khumalo',
        authorPhoto: PROFILES_BY_ID.sc_siyabonga_khumalo.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Sanibonani bafe2! 🇿🇦 Ngiqala i-BCom Financial Accountancy ngo-2027 e-NWU Mahikeng. Ngubani omunye oqala i-ACCF111 no-BMAN111? Asakheni i-study group manje ngaphambi kokuba kuqale amakilasi e-A3 Teaching Centre! 📊🔥 #NWU2027 #ACCF111 #BMAN111',
        locationPing: { enabled: true, code: 'A3', label: 'A3 · Teaching Centre', lat: -25.82635, lng: 25.60920, source: 'campus-tag' },
        moduleTags: ['ACCF111', 'BMAN111'],
        hashTags: ['NWU2027', 'ACCF111', 'BMAN111'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_nompumelelo_nkosi', 'sc_thabo_mokoena', 'sc_katlego_molefe', 'sc_bongani_dlamini', 'sc_naledi_sithole'],
        reactions: {
          sc_nompumelelo_nkosi: '🔥',
          sc_thabo_mokoena: '👏',
          sc_katlego_molefe: '❤️',
          sc_bongani_dlamini: '🔥',
          sc_naledi_sithole: '❤️'
        },
        commentsCount: 3,
        createdAt: secsAgo(1.2)
      },
      {
        id: 'sc_post_thabo_hms_2027',
        isShowcase: true,
        authorId: 'sc_thabo_mokoena',
        authorName: 'Thabo Mokoena',
        authorPhoto: PROFILES_BY_ID.sc_thabo_mokoena.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Where are my fellow 2027 Human Movement Sciences students at?! ⚽🏋🏾‍♂️ Putting together a casual 5-a-side football & fitness icebreaker at Block D Courts this Saturday so we know faces before Orientation Week. Drop a comment or tap Explore → Events to RSVP! #HMS2027 #NWU2027 #Football',
        locationPing: { enabled: true, code: 'D2-Courts', label: 'D2 · Courts', lat: -25.82805, lng: 25.60815, source: 'campus-tag' },
        moduleTags: ['MBWK111', 'ANAT111'],
        hashTags: ['HMS2027', 'NWU2027', 'Football'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_zanele_mthembu', 'sc_siyabonga_khumalo', 'sc_kagiso_phiri', 'sc_katlego_molefe', 'sc_anke_vandermerwe', 'sc_mpho_tshabalala'],
        reactions: {
          sc_zanele_mthembu: '🔥',
          sc_siyabonga_khumalo: '🔥',
          sc_kagiso_phiri: '👏',
          sc_katlego_molefe: '❤️',
          sc_anke_vandermerwe: '❤️',
          sc_mpho_tshabalala: '👏'
        },
        commentsCount: 3,
        createdAt: secsAgo(2.6)
      },
      {
        id: 'sc_post_katlego_guide_2027',
        isShowcase: true,
        authorId: 'sc_katlego_molefe',
        authorName: 'Katlego Molefe',
        authorPhoto: PROFILES_BY_ID.sc_katlego_molefe.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: '2027 First-Year Survival Cheat Sheet for NWU Mahikeng 🎓✨\n\n1. Know the big 3 buildings: A6 is Great Hall (most big exams happen here), A7 is the Library (2nd floor quiet pods save lives), and A3 is the Teaching Centre.\n2. Add your modules in Edit Profile so Unibo builds your offline timetable automatically.\n3. Check the 360° Campus Tour before Day 1 so you never get lost looking for A1–A14.\n4. Never buy full-price textbooks first week — check Student Hustle right here on Unibo first! #NWU2027 #CMPG111 #FreshersGuide',
        moduleTags: ['CMPG111', 'MTHS111'],
        hashTags: ['NWU2027', 'CMPG111', 'FreshersGuide'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_naledi_sithole', 'sc_thabo_mokoena', 'sc_lerato_modise', 'sc_siyabonga_khumalo', 'sc_zanele_mthembu', 'sc_bongani_dlamini', 'sc_anke_vandermerwe', 'sc_sipho_ndlovu'],
        reactions: {
          sc_naledi_sithole: '🔥',
          sc_thabo_mokoena: '👏',
          sc_lerato_modise: '❤️',
          sc_siyabonga_khumalo: '👏',
          sc_zanele_mthembu: '❤️',
          sc_bongani_dlamini: '🔥',
          sc_anke_vandermerwe: '👏',
          sc_sipho_ndlovu: '🔥'
        },
        commentsCount: 3,
        createdAt: secsAgo(4.1)
      },
      {
        id: 'sc_post_kagiso_poll_chill',
        isShowcase: true,
        authorId: 'sc_kagiso_phiri',
        authorName: 'Kagiso Phiri',
        authorPhoto: PROFILES_BY_ID.sc_kagiso_phiri.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Helping incoming 2027 students learn the ropes — seniors, settle this once and for all 👇 Where is the BEST spot between lectures on Mahikeng campus? #MahikengLife #NWU2027',
        moduleTags: [],
        hashTags: ['MahikengLife', 'NWU2027'],
        visibility: 'public',
        isAnonymous: false,
        poll: {
          question: 'Best chill & recharge spot between lectures?',
          options: [
            'A7 Library steps & Wi-Fi zone',
            'Student Centre food strip',
            'A6 Great Hall shady lawn',
            'Block D Courts & Pool side'
          ],
          votes: {
            sc_katlego_molefe: 'A7 Library steps & Wi-Fi zone',
            sc_naledi_sithole: 'A7 Library steps & Wi-Fi zone',
            sc_anke_vandermerwe: 'A7 Library steps & Wi-Fi zone',
            sc_nompumelelo_nkosi: 'Student Centre food strip',
            sc_mpho_tshabalala: 'Student Centre food strip',
            sc_sipho_ndlovu: 'A6 Great Hall shady lawn',
            sc_thabo_mokoena: 'Block D Courts & Pool side',
            sc_zanele_mthembu: 'Block D Courts & Pool side'
          }
        },
        likes: ['sc_thabo_mokoena', 'sc_nompumelelo_nkosi', 'sc_mpho_tshabalala', 'sc_lerato_modise'],
        reactions: {
          sc_thabo_mokoena: '😂',
          sc_nompumelelo_nkosi: '❤️',
          sc_mpho_tshabalala: '🔥',
          sc_lerato_modise: '❤️'
        },
        commentsCount: 2,
        createdAt: secsAgo(5.8)
      },
      {
        id: 'sc_post_bongani_zulu_res',
        isShowcase: true,
        authorId: 'sc_bongani_dlamini',
        authorName: 'Bongani Dlamini',
        authorPhoto: PROFILES_BY_ID.sc_bongani_dlamini.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Sawubona bantu base-Mahikeng! 🙌 Ngisuka ePietermaritzburg (KZN) ngizoqala i-BSc Agriculture ngo-2027. Ngicela ukubuza — ama-res ase-Unit 5 anjani nge-Wi-Fi nokuphepha uma uhamba uya e-Gate 2? Ngiyabonga kakhulu! 🏠📚 #NWU2027 #Residences',
        moduleTags: ['ANSC111'],
        hashTags: ['NWU2027', 'Residences'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_siyabonga_khumalo', 'sc_nompumelelo_nkosi', 'sc_mpho_tshabalala', 'sc_anke_vandermerwe'],
        reactions: {
          sc_siyabonga_khumalo: '❤️',
          sc_nompumelelo_nkosi: '👏',
          sc_mpho_tshabalala: '❤️',
          sc_anke_vandermerwe: '❤️'
        },
        commentsCount: 3,
        createdAt: secsAgo(7.5)
      },
      {
        id: 'sc_post_naledi_cmpg111',
        isShowcase: true,
        authorId: 'sc_naledi_sithole',
        authorName: 'Naledi Sithole',
        authorPhoto: PROFILES_BY_ID.sc_naledi_sithole.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Any other 2027 BSc CS & IT students already nervous about CMPG111 and MTHS111? 😅💻 Do we need a super high-spec laptop or will an 8GB RAM Core i5 handle first-year Python/Java? Also keen to join a weekend coding study squad! #CMPG111 #MTHS111 #NWU2027',
        moduleTags: ['CMPG111', 'MTHS111'],
        hashTags: ['CMPG111', 'MTHS111', 'NWU2027'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_katlego_molefe', 'sc_thabo_mokoena', 'sc_siyabonga_khumalo'],
        reactions: {
          sc_katlego_molefe: '👏',
          sc_thabo_mokoena: '😂',
          sc_siyabonga_khumalo: '❤️'
        },
        commentsCount: 2,
        createdAt: secsAgo(9.2)
      },
      {
        id: 'sc_post_lerato_law_books',
        isShowcase: true,
        authorId: 'sc_lerato_modise',
        authorName: 'Lerato Modise',
        authorPhoto: PROFILES_BY_ID.sc_lerato_modise.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Senior LLB students please help a 2027 first-year out ⚖️✨ For IURI111 and IURI121, which textbooks are actually essential to buy hardcopy and which ones are fine on eFundi? Trying to stretch my book allowance wisely! #IURI111 #LLB #NWU2027',
        moduleTags: ['IURI111', 'IURI121'],
        hashTags: ['IURI111', 'LLB', 'NWU2027'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_sipho_ndlovu', 'sc_nompumelelo_nkosi', 'sc_anke_vandermerwe'],
        reactions: {
          sc_sipho_ndlovu: '👏',
          sc_nompumelelo_nkosi: '❤️',
          sc_anke_vandermerwe: '❤️'
        },
        commentsCount: 2,
        createdAt: secsAgo(11.4)
      },
      {
        id: 'sc_post_whisper_freshers',
        isShowcase: true,
        authorId: 'sc_zanele_mthembu',
        authorName: 'Campus Whisper #2027',
        authorPhoto: null,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Honest question for seniors — is it normal to feel lowkey overwhelmed moving away from home for the first time in 2027? Excited for Mahikeng campus but also hoping it’s easy to make real friends in week 1 🥺💜 #CampusWhisper #NWU2027',
        moduleTags: [],
        hashTags: ['CampusWhisper', 'NWU2027'],
        visibility: 'public',
        isAnonymous: true,
        likes: ['sc_anke_vandermerwe', 'sc_thabo_mokoena', 'sc_naledi_sithole', 'sc_lerato_modise', 'sc_nompumelelo_nkosi', 'sc_mpho_tshabalala', 'sc_bongani_dlamini'],
        reactions: {
          sc_anke_vandermerwe: '❤️',
          sc_thabo_mokoena: '❤️',
          sc_naledi_sithole: '❤️',
          sc_lerato_modise: '❤️',
          sc_nompumelelo_nkosi: '👏',
          sc_mpho_tshabalala: '❤️',
          sc_bongani_dlamini: '🔥'
        },
        commentsCount: 3,
        createdAt: secsAgo(13.8)
      },
      {
        id: 'sc_post_nompumelelo_hustle',
        isShowcase: true,
        authorId: 'sc_nompumelelo_nkosi',
        authorName: 'Nompumelelo Nkosi',
        authorPhoto: PROFILES_BY_ID.sc_nompumelelo_nkosi.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Bafwethu! Orientation Week slots for clean Knotless Braids & Cornrows (Unit 5 / On-Campus) are now open on Student Hustle 💅✨ Plus I listed my spotless ACCF111 + BMAN111 + ECON111 first-year textbook bundle for R620. DM or tap the Hustle tab! #StudentHustle #ACCF111',
        imageURL: 'https://images.unsplash.com/photo-1522337360788-8b13dee7a37e?w=800&h=600&fit=crop',
        mediaType: 'image',
        moduleTags: ['ACCF111', 'BMAN111'],
        hashTags: ['StudentHustle', 'ACCF111'],
        visibility: 'public',
        isAnonymous: false,
        likes: ['sc_lerato_modise', 'sc_zanele_mthembu', 'sc_mpho_tshabalala', 'sc_siyabonga_khumalo'],
        reactions: {
          sc_lerato_modise: '🔥',
          sc_zanele_mthembu: '❤️',
          sc_mpho_tshabalala: '👏',
          sc_siyabonga_khumalo: '👏'
        },
        commentsCount: 2,
        createdAt: secsAgo(16.5)
      },
      {
        id: 'sc_post_2027_study_poll',
        isShowcase: true,
        authorId: 'sc_anke_vandermerwe',
        authorName: 'Anke van der Merwe',
        authorPhoto: PROFILES_BY_ID.sc_anke_vandermerwe.photoURL,
        authorUni: 'NWU',
        campus: 'Mahikeng',
        content: 'Incoming 2027 crew! We are putting together the free First-Year Welcome Walk starting at A7 Library next week 🌻 Which part of campus do you want us to cover first? #NWU2027 #Orientation',
        moduleTags: ['ALDE111'],
        hashTags: ['NWU2027', 'Orientation'],
        visibility: 'public',
        isAnonymous: false,
        poll: {
          question: 'What do 2027 first-years want most on the Welcome Walk?',
          options: [
            'Lecture halls (A3 Teaching Centre & Block B)',
            'A7 Library & A6 Great Hall exam venues',
            'Unit 5 accredited res & Gate 2 food spots',
            'Sports precinct (D1 Pool & D2 Courts)'
          ],
          votes: {
            sc_naledi_sithole: 'A7 Library & A6 Great Hall exam venues',
            sc_siyabonga_khumalo: 'Lecture halls (A3 Teaching Centre & Block B)',
            sc_lerato_modise: 'A7 Library & A6 Great Hall exam venues',
            sc_bongani_dlamini: 'Unit 5 accredited res & Gate 2 food spots',
            sc_thabo_mokoena: 'Sports precinct (D1 Pool & D2 Courts)',
            sc_zanele_mthembu: 'Sports precinct (D1 Pool & D2 Courts)'
          }
        },
        likes: ['sc_thabo_mokoena', 'sc_naledi_sithole', 'sc_bongani_dlamini', 'sc_katlego_molefe'],
        reactions: {
          sc_thabo_mokoena: '🔥',
          sc_naledi_sithole: '❤️',
          sc_bongani_dlamini: '👏',
          sc_katlego_molefe: '❤️'
        },
        commentsCount: 2,
        createdAt: secsAgo(19.0)
      }
    ];
  }

  // ─── 3. Coherent Threaded Comments for Showcase Posts ───
  function buildCommentsMap() {
    return {
      sc_post_siyabonga_zulu_2027: [
        {
          id: 'sc_c_siya_1',
          authorId: 'sc_nompumelelo_nkosi',
          authorName: 'Nompumelelo Nkosi',
          authorPhoto: PROFILES_BY_ID.sc_nompumelelo_nkosi.photoURL,
          text: 'Wamkelekile e-Mahikeng Siyabonga! 🎉 Ngena ku-BCom ACCF111 study group ku-Groups tab, ngizokuthumelela ama-past papers no-BMAN111 summaries.',
          likes: ['sc_siyabonga_khumalo', 'sc_katlego_molefe'],
          replyTo: null,
          createdAt: secsAgo(0.9)
        },
        {
          id: 'sc_c_siya_2',
          authorId: 'sc_siyabonga_khumalo',
          authorName: 'Siyabonga Khumalo',
          authorPhoto: PROFILES_BY_ID.sc_siyabonga_khumalo.photoURL,
          text: 'Ngiyabonga kakhulu sisi! Ngizojjoyina manje 🙌🔥',
          likes: ['sc_nompumelelo_nkosi'],
          replyTo: 'sc_c_siya_1',
          createdAt: secsAgo(0.6)
        },
        {
          id: 'sc_c_siya_3',
          authorId: 'sc_katlego_molefe',
          authorName: 'Katlego Molefe',
          authorPhoto: PROFILES_BY_ID.sc_katlego_molefe.photoURL,
          text: 'Also check out our Pre-Semester Study Kickoff at A3 Teaching Centre in Explore → Events!',
          likes: ['sc_siyabonga_khumalo'],
          replyTo: null,
          createdAt: secsAgo(0.4)
        }
      ],
      sc_post_thabo_hms_2027: [
        {
          id: 'sc_c_thabo_1',
          authorId: 'sc_zanele_mthembu',
          authorName: 'Zanele Mthembu',
          authorPhoto: PROFILES_BY_ID.sc_zanele_mthembu.photoURL,
          text: 'Count me IN! Also starting Human Movement Sciences in 2027 🔥 Let’s make an HMS 2027 fitness crew from day one!',
          likes: ['sc_thabo_mokoena', 'sc_kagiso_phiri'],
          replyTo: null,
          createdAt: secsAgo(2.1)
        },
        {
          id: 'sc_c_thabo_2',
          authorId: 'sc_siyabonga_khumalo',
          authorName: 'Siyabonga Khumalo',
          authorPhoto: PROFILES_BY_ID.sc_siyabonga_khumalo.photoURL,
          text: 'Nami ngizobe ngikhona mfethu ⚽ Angidlali ne-BCom kodwa ibhola ngiyalingena!',
          likes: ['sc_thabo_mokoena', 'sc_zanele_mthembu'],
          replyTo: null,
          createdAt: secsAgo(1.7)
        },
        {
          id: 'sc_c_thabo_3',
          authorId: 'sc_thabo_mokoena',
          authorName: 'Thabo Mokoena',
          authorPhoto: PROFILES_BY_ID.sc_thabo_mokoena.photoURL,
          text: 'Sharp! Everyone is welcome — just bring trainers and water. See you at D2 Courts!',
          likes: ['sc_zanele_mthembu', 'sc_siyabonga_khumalo'],
          replyTo: 'sc_c_thabo_1',
          createdAt: secsAgo(1.3)
        }
      ],
      sc_post_katlego_guide_2027: [
        {
          id: 'sc_c_kat_1',
          authorId: 'sc_naledi_sithole',
          authorName: 'Naledi Sithole',
          authorPhoto: PROFILES_BY_ID.sc_naledi_sithole.photoURL,
          text: 'This just saved me so much stress 😭 Literally just explored A6 Great Hall and A7 Library on the 360° tour!',
          likes: ['sc_katlego_molefe', 'sc_anke_vandermerwe'],
          replyTo: null,
          createdAt: secsAgo(3.5)
        },
        {
          id: 'sc_c_kat_2',
          authorId: 'sc_bongani_dlamini',
          authorName: 'Bongani Dlamini',
          authorPhoto: PROFILES_BY_ID.sc_bongani_dlamini.photoURL,
          text: 'Siyabonga broer! I-offline timetable izosisiza kakhulu uma i-data iphelile 🙏',
          likes: ['sc_katlego_molefe'],
          replyTo: null,
          createdAt: secsAgo(2.9)
        },
        {
          id: 'sc_c_kat_3',
          authorId: 'sc_anke_vandermerwe',
          authorName: 'Anke van der Merwe',
          authorPhoto: PROFILES_BY_ID.sc_anke_vandermerwe.photoURL,
          text: 'Pinning this mentally for everyone joining our Welcome Walk next week 🌻',
          likes: ['sc_katlego_molefe'],
          replyTo: null,
          createdAt: secsAgo(2.2)
        }
      ],
      sc_post_kagiso_poll_chill: [
        {
          id: 'sc_c_kag_1',
          authorId: 'sc_mpho_tshabalala',
          authorName: 'Mpho Tshabalala',
          authorPhoto: PROFILES_BY_ID.sc_mpho_tshabalala.photoURL,
          text: 'Student Centre food strip wins every time — good coffee + kota between back-to-back lectures 😂🔥',
          likes: ['sc_kagiso_phiri', 'sc_nompumelelo_nkosi'],
          replyTo: null,
          createdAt: secsAgo(4.9)
        },
        {
          id: 'sc_c_kag_2',
          authorId: 'sc_katlego_molefe',
          authorName: 'Katlego Molefe',
          authorPhoto: PROFILES_BY_ID.sc_katlego_molefe.photoURL,
          text: 'A7 Library steps for the fast Eduroam Wi-Fi — non-negotiable for CS students 💻',
          likes: ['sc_naledi_sithole'],
          replyTo: null,
          createdAt: secsAgo(4.2)
        }
      ],
      sc_post_bongani_zulu_res: [
        {
          id: 'sc_c_bong_1',
          authorId: 'sc_nompumelelo_nkosi',
          authorName: 'Nompumelelo Nkosi',
          authorPhoto: PROFILES_BY_ID.sc_nompumelelo_nkosi.photoURL,
          text: 'Unit 5 ihamba phambili Bongani! Ama-res amaningi ane-fibre Wi-Fi futhi kuseduze ne-Gate 2. Bheka uhlu lwama-650 accredited residences khona la ku-Unibo (Explore → Residences)!',
          likes: ['sc_bongani_dlamini', 'sc_siyabonga_khumalo'],
          replyTo: null,
          createdAt: secsAgo(6.8)
        },
        {
          id: 'sc_c_bong_2',
          authorId: 'sc_mpho_tshabalala',
          authorName: 'Mpho Tshabalala',
          authorPhoto: PROFILES_BY_ID.sc_mpho_tshabalala.photoURL,
          text: 'Always check the NSFAS accredited badge before paying any deposit! Unibo’s Residences tab has verified landlord WhatsApp & call buttons too.',
          likes: ['sc_bongani_dlamini', 'sc_nompumelelo_nkosi'],
          replyTo: null,
          createdAt: secsAgo(6.1)
        },
        {
          id: 'sc_c_bong_3',
          authorId: 'sc_bongani_dlamini',
          authorName: 'Bongani Dlamini',
          authorPhoto: PROFILES_BY_ID.sc_bongani_dlamini.photoURL,
          text: 'Ngiyabonga kakhulu bafe2, sengizihlolele ama-res amahle ku-Map view 🙌',
          likes: ['sc_nompumelelo_nkosi', 'sc_mpho_tshabalala'],
          replyTo: 'sc_c_bong_1',
          createdAt: secsAgo(5.4)
        }
      ],
      sc_post_naledi_cmpg111: [
        {
          id: 'sc_c_nal_1',
          authorId: 'sc_katlego_molefe',
          authorName: 'Katlego Molefe',
          authorPhoto: PROFILES_BY_ID.sc_katlego_molefe.photoURL,
          text: 'An 8GB Core i5 with an SSD is 100% more than enough for CMPG111 & CMPG121! Join our CMPG111 Study Lab in Groups — we’ll help everyone set up Python & VS Code week 1.',
          likes: ['sc_naledi_sithole'],
          replyTo: null,
          createdAt: secsAgo(8.5)
        },
        {
          id: 'sc_c_nal_2',
          authorId: 'sc_naledi_sithole',
          authorName: 'Naledi Sithole',
          authorPhoto: PROFILES_BY_ID.sc_naledi_sithole.photoURL,
          text: 'Huge relief, thank you!! Joining the CMPG111 group right now 💻✨',
          likes: ['sc_katlego_molefe'],
          replyTo: 'sc_c_nal_1',
          createdAt: secsAgo(8.0)
        }
      ],
      sc_post_lerato_law_books: [
        {
          id: 'sc_c_ler_1',
          authorId: 'sc_sipho_ndlovu',
          authorName: 'Sipho Ndlovu',
          authorPhoto: PROFILES_BY_ID.sc_sipho_ndlovu.photoURL,
          text: 'Buy Introduction to Law (IURI111) secondhand — everything else (cases & legislation) is posted on eFundi or available in A7 Library reserve! Join our LLB 1st-Year squad for free case summary templates ⚖️',
          likes: ['sc_lerato_modise'],
          replyTo: null,
          createdAt: secsAgo(10.6)
        },
        {
          id: 'sc_c_ler_2',
          authorId: 'sc_lerato_modise',
          authorName: 'Lerato Modise',
          authorPhoto: PROFILES_BY_ID.sc_lerato_modise.photoURL,
          text: 'Thank you so much Sipho! Definitely attending the Moot Court intro too 🙌',
          likes: ['sc_sipho_ndlovu'],
          replyTo: 'sc_c_ler_1',
          createdAt: secsAgo(9.9)
        }
      ],
      sc_post_whisper_freshers: [
        {
          id: 'sc_c_wh_1',
          authorId: 'sc_anke_vandermerwe',
          authorName: 'Anke van der Merwe',
          authorPhoto: PROFILES_BY_ID.sc_anke_vandermerwe.photoURL,
          text: '1000% normal! Almost every single person feels that way on Day 1. Add your interests in Edit Profile and come to the Welcome Walk — you’ll leave with a whole friend group 💜',
          likes: ['sc_lerato_modise', 'sc_naledi_sithole'],
          replyTo: null,
          createdAt: secsAgo(12.9)
        },
        {
          id: 'sc_c_wh_2',
          authorId: 'sc_nompumelelo_nkosi',
          authorName: 'Nompumelelo Nkosi',
          authorPhoto: PROFILES_BY_ID.sc_nompumelelo_nkosi.photoURL,
          text: 'Ungesabi nhlobo! Mahikeng feels like home within two weeks — siyabambisana la 💛',
          likes: ['sc_anke_vandermerwe', 'sc_bongani_dlamini'],
          replyTo: null,
          createdAt: secsAgo(12.2)
        },
        {
          id: 'sc_c_wh_3',
          authorId: 'sc_thabo_mokoena',
          authorName: 'Thabo Mokoena',
          authorPhoto: PROFILES_BY_ID.sc_thabo_mokoena.photoURL,
          text: 'Same boat! That’s why we’re doing the Saturday football & fitness hangout before classes even start 🙌',
          likes: ['sc_anke_vandermerwe'],
          replyTo: null,
          createdAt: secsAgo(11.6)
        }
      ],
      sc_post_nompumelelo_hustle: [
        {
          id: 'sc_c_nom_1',
          authorId: 'sc_lerato_modise',
          authorName: 'Lerato Modise',
          authorPhoto: PROFILES_BY_ID.sc_lerato_modise.photoURL,
          text: 'Booking a Knotless Braids slot for Orientation Week ASAP 😍✨',
          likes: ['sc_nompumelelo_nkosi'],
          replyTo: null,
          createdAt: secsAgo(15.2)
        },
        {
          id: 'sc_c_nom_2',
          authorId: 'sc_siyabonga_khumalo',
          authorName: 'Siyabonga Khumalo',
          authorPhoto: PROFILES_BY_ID.sc_siyabonga_khumalo.photoURL,
          text: 'Sisi, ngicela ungigcinele leyo BCom textbook bundle! Ngizokubhalela ku-chat 🙏',
          likes: ['sc_nompumelelo_nkosi'],
          replyTo: null,
          createdAt: secsAgo(14.5)
        }
      ],
      sc_post_2027_study_poll: [
        {
          id: 'sc_c_ank_1',
          authorId: 'sc_thabo_mokoena',
          authorName: 'Thabo Mokoena',
          authorPhoto: PROFILES_BY_ID.sc_thabo_mokoena.photoURL,
          text: 'Voted! Can’t wait to see A6 Great Hall & Block D sports grounds in person 🙌',
          likes: ['sc_anke_vandermerwe'],
          replyTo: null,
          createdAt: secsAgo(17.8)
        },
        {
          id: 'sc_c_ank_2',
          authorId: 'sc_naledi_sithole',
          authorName: 'Naledi Sithole',
          authorPhoto: PROFILES_BY_ID.sc_naledi_sithole.photoURL,
          text: 'Definitely A7 Library and A3 Teaching Centre so I don’t walk into the wrong lecture hall on Monday 😂',
          likes: ['sc_anke_vandermerwe', 'sc_katlego_molefe'],
          replyTo: null,
          createdAt: secsAgo(16.9)
        }
      ]
    };
  }

  // ─── 4. Authentic South African Student Hustle Listings ───
  function buildListings() {
    return [
      {
        id: 'sc_list_bcom_books',
        isShowcase: true,
        title: 'BCom 1st-Year Bundle (ACCF111 + BMAN111 + ECON111)',
        description: 'Clean, lightly highlighted 1st-year BCom textbooks plus printed past exam memos. Meet at A7 Library or Unit 5.',
        price: 620,
        category: 'Books',
        condition: 'Good',
        location: 'Unit 5 / A7 Library',
        sellerId: 'sc_nompumelelo_nkosi',
        sellerName: 'Nompumelelo Nkosi',
        imageURL: 'https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=600&h=600&fit=crop',
        views: 54,
        interestCount: 7,
        status: 'active',
        createdAt: secsAgo(3)
      },
      {
        id: 'sc_list_braids',
        isShowcase: true,
        title: 'Knotless Braids & Neat Cornrows (Unit 5 / Campus)',
        description: 'Student-friendly prices for Orientation Week! Small/Medium knotless braids, straight-backs & boho twists. Clean space in Unit 5.',
        price: 280,
        category: 'Services',
        condition: 'Service',
        location: 'Unit 5 · Gate 2',
        sellerId: 'sc_nompumelelo_nkosi',
        sellerName: 'Nompumelelo Nkosi',
        imageURL: 'https://images.unsplash.com/photo-1522337360788-8b13dee7a37e?w=600&h=600&fit=crop',
        views: 89,
        interestCount: 12,
        status: 'active',
        createdAt: secsAgo(5)
      },
      {
        id: 'sc_list_casio',
        isShowcase: true,
        title: 'Casio fx-991ZA Plus II Scientific Calculator',
        description: 'NWU exam-approved scientific calculator with protective slide cover. Perfect for MTHS111, STFM111 & ACCF111.',
        price: 290,
        category: 'Tech',
        condition: 'Like New',
        location: 'A3 Teaching Centre',
        sellerId: 'sc_katlego_molefe',
        sellerName: 'Katlego Molefe',
        imageURL: 'https://images.unsplash.com/photo-1587145820266-a5951ee6f620?w=600&h=600&fit=crop',
        views: 43,
        interestCount: 5,
        status: 'active',
        createdAt: secsAgo(9)
      },
      {
        id: 'sc_list_cmpg_notes',
        isShowcase: true,
        title: 'CMPG111 & CMPG121 Python/Java Exam Pack + Code Walkthroughs',
        description: 'Distinction-level summary notes, recursion trace tables, and annotated past papers for 1st-year CS & IT students.',
        price: 95,
        category: 'Notes',
        condition: 'Digital + Print',
        location: 'A7 Library',
        sellerId: 'sc_katlego_molefe',
        sellerName: 'Katlego Molefe',
        imageURL: 'https://images.unsplash.com/photo-1517842645767-c639042777db?w=600&h=600&fit=crop',
        views: 72,
        interestCount: 9,
        status: 'active',
        createdAt: secsAgo(12)
      },
      {
        id: 'sc_list_kota',
        isShowcase: true,
        title: 'Loaded Campus Kota + Cold Drink Combo (Free Gate 2 Drop)',
        description: 'Fresh chips, russian, cheese, polony, egg & atchar made to order daily 11:00–19:00. Fast delivery to Unit 5 & campus gates!',
        price: 55,
        category: 'Other',
        condition: 'Fresh Daily',
        location: 'Gate 2 · Unit 5',
        sellerId: 'sc_mpho_tshabalala',
        sellerName: 'Mpho Tshabalala',
        imageURL: 'https://images.unsplash.com/photo-1565299585323-38d6b0865b47?w=600&h=600&fit=crop',
        views: 112,
        interestCount: 16,
        status: 'active',
        createdAt: secsAgo(6)
      },
      {
        id: 'sc_list_fridge',
        isShowcase: true,
        title: 'Defy 90L Res Mini Bar Fridge (Spotless, Freezes Fast)',
        description: 'Graduating LLB senior selling my reliable res bar fridge. Quiet compressor, fits cleanly under res desk. Ideal for incoming 2027 student!',
        price: 1450,
        category: 'Tech',
        condition: 'Used · Excellent',
        location: 'Sol Plaatje Res',
        sellerId: 'sc_sipho_ndlovu',
        sellerName: 'Sipho Ndlovu',
        imageURL: 'https://images.unsplash.com/photo-1584568694244-14fbdf83bd30?w=600&h=600&fit=crop',
        views: 96,
        interestCount: 11,
        status: 'active',
        createdAt: secsAgo(18)
      },
      {
        id: 'sc_list_shoots',
        isShowcase: true,
        title: '2027 Fresher & Graduation Portrait Shoots (15 Edited Photos)',
        description: 'Golden-hour DSLR portrait sessions around A6 lawn & Library precinct. Same-day turnaround for your Unibo & IG profile!',
        price: 250,
        category: 'Services',
        condition: 'Service',
        location: 'NWU Mahikeng Campus',
        sellerId: 'sc_kagiso_phiri',
        sellerName: 'Kagiso Phiri',
        imageURL: 'https://images.unsplash.com/photo-1516035069371-29a1b244cc32?w=600&h=600&fit=crop',
        views: 61,
        interestCount: 8,
        status: 'active',
        createdAt: secsAgo(22)
      }
    ];
  }

  // ─── 5. Coherent Future Campus Events (auto-dated relative to today so they stay live!) ───
  function buildEvents() {
    return [
      {
        id: 'sc_evt_welcome_walk_2027',
        isShowcase: true,
        title: '2027 First-Year Welcome Walk & Campus Tour',
        description: 'Guided walkthrough of A7 Library, A6 Great Hall (exam venue), A3 Teaching Centre, Student Centre & Gate 2 for incoming 2027 students. Meet new classmates before lectures start!',
        date: buildRelativeDate(2),
        time: '10:00',
        location: 'A7 · Library Steps',
        locationName: 'A7 · Library Steps',
        lat: -25.82652,
        lng: 25.60980,
        geoLat: -25.82652,
        geoLng: 25.60980,
        category: 'Orientation',
        creatorName: 'Anke van der Merwe & Katlego Molefe',
        createdBy: 'sc_anke_vandermerwe',
        going: ['sc_anke_vandermerwe', 'sc_katlego_molefe', 'sc_naledi_sithole', 'sc_thabo_mokoena', 'sc_siyabonga_khumalo', 'sc_lerato_modise', 'sc_bongani_dlamini'],
        gradient: 'linear-gradient(135deg, #4338CA 0%, #6D28D9 100%)',
        isCurated: true
      },
      {
        id: 'sc_evt_hms_football_2027',
        isShowcase: true,
        title: '2027 5-a-Side Football & Fitness Icebreaker',
        description: 'Casual 5-a-side games & stretching session hosted by incoming 2027 Human Movement Sciences students. All faculties welcome — bring trainers and water!',
        date: buildRelativeDate(4),
        time: '16:30',
        location: 'D2 · Courts & Sports Field',
        locationName: 'D2 · Courts & Sports Field',
        lat: -25.82805,
        lng: 25.60815,
        geoLat: -25.82805,
        geoLng: 25.60815,
        category: 'Sports',
        creatorName: 'Thabo Mokoena & Zanele Mthembu',
        createdBy: 'sc_thabo_mokoena',
        going: ['sc_thabo_mokoena', 'sc_zanele_mthembu', 'sc_siyabonga_khumalo', 'sc_bongani_dlamini', 'sc_kagiso_phiri'],
        gradient: 'linear-gradient(135deg, #065F46 0%, #059669 100%)',
        isCurated: true
      },
      {
        id: 'sc_evt_study_kickoff_a3',
        isShowcase: true,
        title: 'ACCF111 & CMPG111 Pre-Semester Study Kickoff',
        description: 'Peer-led warm-up in English & isiZulu covering first-week accounting basics, Python setup, eFundi tips, and forming study squads.',
        date: buildRelativeDate(5),
        time: '14:00',
        location: 'A3 · Teaching Centre Hall 102',
        locationName: 'A3 · Teaching Centre Hall 102',
        lat: -25.82635,
        lng: 25.60920,
        geoLat: -25.82635,
        geoLng: 25.60920,
        category: 'Academic',
        creatorName: 'Katlego Molefe & Nompumelelo Nkosi',
        createdBy: 'sc_katlego_molefe',
        going: ['sc_katlego_molefe', 'sc_nompumelelo_nkosi', 'sc_siyabonga_khumalo', 'sc_naledi_sithole'],
        gradient: 'linear-gradient(135deg, #1E1B4B 0%, #3730A3 100%)',
        isCurated: true
      },
      {
        id: 'sc_evt_great_hall_qa',
        isShowcase: true,
        title: 'NSFAS, Registration & Exam Venues Q&A',
        description: 'Senior mentors answer every question on student cards, NSFAS allowances, accredited Unit 5 residences, and how exams work at A6 Great Hall.',
        date: buildRelativeDate(6),
        time: '13:00',
        location: 'A6 · Great Hall',
        locationName: 'A6 · Great Hall',
        lat: -25.82672,
        lng: 25.60965,
        geoLat: -25.82672,
        geoLng: 25.60965,
        category: 'Campus Life',
        creatorName: 'Sipho Ndlovu',
        createdBy: 'sc_sipho_ndlovu',
        going: ['sc_sipho_ndlovu', 'sc_lerato_modise', 'sc_bongani_dlamini', 'sc_mpho_tshabalala'],
        gradient: 'linear-gradient(135deg, #31102F 0%, #701A75 100%)',
        isCurated: true
      },
      {
        id: 'sc_evt_sunset_chill',
        isShowcase: true,
        title: 'Friday Sunset Amapiano & Acoustic Social',
        description: 'Unwind after campus admin week! Live student DJ set, free portrait snaps, and fresh kotas from Student Hustle vendors.',
        date: buildRelativeDate(7),
        time: '17:00',
        location: 'Student Centre Lawn',
        locationName: 'Student Centre Lawn',
        lat: -25.82695,
        lng: 25.60902,
        geoLat: -25.82695,
        geoLng: 25.60902,
        category: 'Social',
        creatorName: 'Kagiso Phiri',
        createdBy: 'sc_kagiso_phiri',
        going: ['sc_kagiso_phiri', 'sc_thabo_mokoena', 'sc_zanele_mthembu', 'sc_nompumelelo_nkosi', 'sc_mpho_tshabalala'],
        gradient: 'linear-gradient(135deg, #7C2D12 0%, #EA580C 100%)',
        isCurated: true
      }
    ];
  }

  // ─── 6. Coherent Study Groups / Squads ───
  function buildStudyGroups() {
    const memberObj = (ids) => {
      const names = {}, photos = {};
      ids.forEach(id => {
        const u = PROFILES_BY_ID[id];
        if (u) { names[id] = u.displayName; photos[id] = u.photoURL; }
      });
      return { members: ids, memberNames: names, memberPhotos: photos };
    };
    return [
      {
        id: 'sc_grp_nwu2027',
        isShowcase: true,
        groupTitle: 'NWU 2027 First-Years · Mahikeng',
        assignmentTitle: 'Orientation, Res & Registration Hub',
        moduleCode: 'NWU2027',
        description: 'Official peer hangout for incoming 2027 NWU Mahikeng first-years — ask about Unit 5 res, NSFAS, eFundi & meet roommates!',
        status: 'open',
        joinMode: 'open',
        maxSize: 50,
        createdBy: 'sc_anke_vandermerwe',
        ...memberObj(['sc_anke_vandermerwe', 'sc_thabo_mokoena', 'sc_siyabonga_khumalo', 'sc_naledi_sithole', 'sc_zanele_mthembu', 'sc_lerato_modise', 'sc_bongani_dlamini']),
        createdAt: secsAgo(6),
        sampleMessages: [
          { id: 'sc_gm_1', senderId: 'sc_anke_vandermerwe', senderName: 'Anke van der Merwe', text: 'Welcome incoming 2027 squad! 🌻 Drop your degree & where you’re travelling from!', createdAt: secsAgo(5) },
          { id: 'sc_gm_2', senderId: 'sc_bongani_dlamini', senderName: 'Bongani Dlamini', text: 'Sawubona nonke! Bongani from PMB (KZN), starting BSc Agriculture 2027 🐄🙌', createdAt: secsAgo(4.2) },
          { id: 'sc_gm_3', senderId: 'sc_thabo_mokoena', senderName: 'Thabo Mokoena', text: 'Thabo here — Human Movement Sciences 2027! Anyone keen for football on Saturday?', createdAt: secsAgo(3.1) }
        ]
      },
      {
        id: 'sc_grp_hms2027',
        isShowcase: true,
        groupTitle: 'Human Movement Sciences 2027 & Fitness',
        assignmentTitle: 'MBWK111 · ANAT111 · Campus Sports',
        moduleCode: 'MBWK111',
        description: '2027 HMS classmates, anatomy flashcards, gym buddies & Block D 5-a-side football crew.',
        status: 'open',
        joinMode: 'open',
        maxSize: 25,
        createdBy: 'sc_thabo_mokoena',
        ...memberObj(['sc_thabo_mokoena', 'sc_zanele_mthembu', 'sc_mpho_tshabalala']),
        createdAt: secsAgo(8),
        sampleMessages: [
          { id: 'sc_gm_h1', senderId: 'sc_thabo_mokoena', senderName: 'Thabo Mokoena', text: 'Yo HMS 2027! Who’s already looking at the ANAT111 syllabus? 😅', createdAt: secsAgo(6) },
          { id: 'sc_gm_h2', senderId: 'sc_zanele_mthembu', senderName: 'Zanele Mthembu', text: 'Me! Let’s make a shared flashcard deck before classes start + hit D2 courts this weekend 💪⚽', createdAt: secsAgo(5) }
        ]
      },
      {
        id: 'sc_grp_accf111',
        isShowcase: true,
        groupTitle: 'BCom ACCF111 & BMAN111 (isiZulu & Eng)',
        assignmentTitle: 'Trial Balances & Past Papers Squad',
        moduleCode: 'ACCF111',
        description: 'Sifundisana i-ACCF111 no-BMAN111 ngolimi olulula (isiZulu & English). Weekly A3 Teaching Centre prep!',
        status: 'open',
        joinMode: 'open',
        maxSize: 30,
        createdBy: 'sc_nompumelelo_nkosi',
        ...memberObj(['sc_nompumelelo_nkosi', 'sc_siyabonga_khumalo']),
        createdAt: secsAgo(10),
        sampleMessages: [
          { id: 'sc_gm_a1', senderId: 'sc_nompumelelo_nkosi', senderName: 'Nompumelelo Nkosi', text: 'Sanibonani BCom 2027! Bring your Casio calculators to A3 Hall 102 — we start with accounting equations 📊', createdAt: secsAgo(7) },
          { id: 'sc_gm_a2', senderId: 'sc_siyabonga_khumalo', senderName: 'Siyabonga Khumalo', text: 'Siyabonga sisi! Ngizofika ngaphambi kwesikhathi 🔥', createdAt: secsAgo(6.2) }
        ]
      },
      {
        id: 'sc_grp_cmpg111',
        isShowcase: true,
        groupTitle: 'CMPG111 & BSc IT Study Lab',
        assignmentTitle: 'Python Setup, Algorithms & MTHS111',
        moduleCode: 'CMPG111',
        description: 'First-year CS & IT students + 3rd-year peer tutors helping with VS Code, Python labs & past exam walkthroughs.',
        status: 'open',
        joinMode: 'open',
        maxSize: 30,
        createdBy: 'sc_katlego_molefe',
        ...memberObj(['sc_katlego_molefe', 'sc_naledi_sithole']),
        createdAt: secsAgo(14),
        sampleMessages: [
          { id: 'sc_gm_c1', senderId: 'sc_katlego_molefe', senderName: 'Katlego Molefe', text: 'Welcome to CMPG111 Lab! Install Python 3.12 + VS Code before week 1 and ping here if you hit any error 💻', createdAt: secsAgo(9) },
          { id: 'sc_gm_c2', senderId: 'sc_naledi_sithole', senderName: 'Naledi Sithole', text: 'Got VS Code running! Ready for our first study session at A7 Library 🚀', createdAt: secsAgo(8.1) }
        ]
      },
      {
        id: 'sc_grp_llb111',
        isShowcase: true,
        groupTitle: 'LLB First-Year & Moot Prep',
        assignmentTitle: 'IURI111 Case Briefs & Legal Writing',
        moduleCode: 'IURI111',
        description: 'Case summary templates, library research walkthroughs, and Moot Court mentoring for incoming 2027 Law students.',
        status: 'open',
        joinMode: 'open',
        maxSize: 25,
        createdBy: 'sc_sipho_ndlovu',
        ...memberObj(['sc_sipho_ndlovu', 'sc_lerato_modise']),
        createdAt: secsAgo(16),
        sampleMessages: [
          { id: 'sc_gm_l1', senderId: 'sc_sipho_ndlovu', senderName: 'Sipho Ndlovu', text: 'Welcome future counsel ⚖️ Remember FIRAC (Facts, Issue, Rule, Application, Conclusion) — it carries you through LLB!', createdAt: secsAgo(11) },
          { id: 'sc_gm_l2', senderId: 'sc_lerato_modise', senderName: 'Lerato Modise', text: 'Writing that down immediately! Thank you Sipho 🙌', createdAt: secsAgo(10.3) }
        ]
      }
    ];
  }

  // ─── 7. Campus Stories (Visible in Stories Bar when Showcase is ON) ───
  function buildStories() {
    const exp = { toDate: () => new Date(Date.now() + 20 * 3600 * 1000) };
    return [
      {
        id: 'sc_story_thabo',
        isShowcase: true,
        authorId: 'sc_thabo_mokoena',
        authorName: 'Thabo Mokoena',
        authorFirstName: 'Thabo',
        authorPhoto: PROFILES_BY_ID.sc_thabo_mokoena.photoURL,
        type: 'text',
        text: '2027 Human Movement Sciences crew! ⚽🏋🏾‍♂️\n5-a-Side Football & Fitness Icebreaker at D2 Courts this weekend — tap Explore → Events!',
        bgColor: '#059669',
        viewedBy: [],
        createdAt: secsAgo(1.5),
        expiresAt: exp
      },
      {
        id: 'sc_story_siya_zulu',
        isShowcase: true,
        authorId: 'sc_siyabonga_khumalo',
        authorName: 'Siyabonga Khumalo',
        authorFirstName: 'Siyabonga',
        authorPhoto: PROFILES_BY_ID.sc_siyabonga_khumalo.photoURL,
        type: 'text',
        text: 'Sanibonani bafe2! 🇿🇦🔥\nNgubani oqala i-BCom ngo-2027 e-NWU Mahikeng? Asixhumane ku-Unibo ngaphambi kwe-Orientation!',
        bgColor: '#5B52E0',
        viewedBy: [],
        createdAt: secsAgo(2.2),
        expiresAt: exp
      },
      {
        id: 'sc_story_katlego',
        isShowcase: true,
        authorId: 'sc_katlego_molefe',
        authorName: 'Katlego Molefe',
        authorFirstName: 'Katlego',
        authorPhoto: PROFILES_BY_ID.sc_katlego_molefe.photoURL,
        type: 'text',
        text: '2027 Pro Tip 📚\nA6 = Great Hall (Exams)\nA7 = Library\nA3 = Teaching Centre\nOpen Explore → 360° Tour to preview campus right now!',
        bgColor: '#1E1B4B',
        viewedBy: [],
        createdAt: secsAgo(3.4),
        expiresAt: exp
      },
      {
        id: 'sc_story_nompumelelo',
        isShowcase: true,
        authorId: 'sc_nompumelelo_nkosi',
        authorName: 'Nompumelelo Nkosi',
        authorFirstName: 'Nompumelelo',
        authorPhoto: PROFILES_BY_ID.sc_nompumelelo_nkosi.photoURL,
        type: 'text',
        text: 'Orientation Week Knotless Braids & Cornrows 💅✨\nUnit 5 & On-Campus · Student prices on Student Hustle!',
        bgColor: '#9333EA',
        viewedBy: [],
        createdAt: secsAgo(4.8),
        expiresAt: exp
      }
    ];
  }

  // Runtime mutable state for in-session showcase interactions (reactions, comments, poll votes, joined groups)
  let _cachedEnabled = null;
  const _inSessionComments = {};
  const _inSessionPostPatch = {};
  const _inSessionGroupJoins = new Set();

  function isEnabled() {
    if (_cachedEnabled !== null) return _cachedEnabled;
    try {
      const stored = localStorage.getItem(SHOWCASE_STORAGE_KEY);
      if (stored === '0' || stored === 'false') { _cachedEnabled = false; return false; }
      if (stored === '1' || stored === 'true') { _cachedEnabled = true; return true; }
    } catch (_) { }
    // Default ON for relaunch week; Admin can toggle OFF anytime in Admin Command Center -> Overview
    _cachedEnabled = true;
    return true;
  }

  function setLocalEnabled(val) {
    _cachedEnabled = !!val;
    try { localStorage.setItem(SHOWCASE_STORAGE_KEY, _cachedEnabled ? '1' : '0'); } catch (_) { }
    return _cachedEnabled;
  }

  function isShowcaseId(id = '') {
    return String(id || '').startsWith('sc_');
  }

  function getPosts() {
    return buildPosts().map(p => {
      const patch = _inSessionPostPatch[p.id];
      return patch ? { ...p, ...patch } : p;
    });
  }

  function patchPost(postId, patch = {}) {
    _inSessionPostPatch[postId] = { ...(_inSessionPostPatch[postId] || {}), ...patch };
  }

  function getCommentsForPost(postId) {
    const base = buildCommentsMap()[postId] || [];
    const added = _inSessionComments[postId] || [];
    return [...added, ...base];
  }

  function addInSessionComment(postId, commentObj) {
    if (!_inSessionComments[postId]) _inSessionComments[postId] = [];
    _inSessionComments[postId].unshift(commentObj);
  }

  function getStudyGroups() {
    return buildStudyGroups().map(g => {
      if (_inSessionGroupJoins.has(g.id)) {
        return { ...g, _joinedInSession: true };
      }
      return g;
    });
  }

  function markGroupJoined(groupId, joined = true) {
    if (joined) _inSessionGroupJoins.add(groupId);
    else _inSessionGroupJoins.delete(groupId);
  }

  global.UNIBO_LAUNCH_SHOWCASE = {
    STORAGE_KEY: SHOWCASE_STORAGE_KEY,
    isEnabled,
    setLocalEnabled,
    isShowcaseId,
    profiles: PROFILES_LIST,
    profilesById: PROFILES_BY_ID,
    getProfile: (uid) => PROFILES_BY_ID[uid] || null,
    getPosts,
    patchPost,
    getCommentsForPost,
    addInSessionComment,
    getListings: buildListings,
    getEvents: buildEvents,
    getStudyGroups,
    markGroupJoined,
    getStories: buildStories,
    getSummaryCounts: () => ({
      profiles: PROFILES_LIST.length,
      posts: buildPosts().length,
      listings: buildListings().length,
      events: buildEvents().length,
      groups: buildStudyGroups().length,
      stories: buildStories().length
    })
  };
})(window);
